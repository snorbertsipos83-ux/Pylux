// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Magyar feliratfordítás (Hungarian live subtitle translation).
//
// Reads the English subtitles from the decoded Remote Play video frames with Apple's on-device
// text recognition (Vision), translates them to Hungarian (DeepL or Claude API) and shows them
// over the stream. Optionally reads the translation aloud with the iPhone's Hungarian voice.
//
// Frames arrive from PyluxVideoDecoder.frameCallback on the decoder thread; only a few frames per
// second are sampled, and all heavy work runs on a private background queue so the stream itself
// is never slowed down.

import AVFoundation
import CoreVideo
import Foundation
import SwiftUI
import Vision

// MARK: - Settings

enum SubtitleProvider: String, CaseIterable, Identifiable {
    case deepl
    case claude

    var id: String { rawValue }

    var title: String {
        switch self {
        case .deepl: return "DeepL (ingyenes kulccsal)"
        case .claude: return "Claude (Anthropic)"
        }
    }
}

enum SubtitleOverlayPosition: String, CaseIterable, Identifiable {
    case bottom
    case top

    var id: String { rawValue }

    var title: String {
        switch self {
        case .bottom: return "Lent (az eredeti felirat helyén)"
        case .top: return "Fent"
        }
    }
}

enum SubtitleKeys {
    static let enabled = "glossa.enabled"
    static let provider = "glossa.provider"
    static let deeplKey = "glossa.deeplKey"
    static let claudeKey = "glossa.claudeKey"
    static let claudeModel = "glossa.claudeModel"
    static let speak = "glossa.speak"
    static let speechRate = "glossa.speechRate"
    static let position = "glossa.position"
    static let fontSize = "glossa.fontSize"
    static let regionTop = "glossa.regionTop"
    static let centerOnly = "glossa.centerOnly"
    static let showOriginal = "glossa.showOriginal"

    static let defaultClaudeModel = "claude-haiku-5-5"

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [
            enabled: true,
            provider: SubtitleProvider.claude.rawValue,
            claudeModel: defaultClaudeModel,
            speak: false,
            speechRate: 0.52,
            position: SubtitleOverlayPosition.bottom.rawValue,
            fontSize: 20.0,
            // Subtitle band: from this fraction of the picture height down to the bottom edge.
            regionTop: 0.62,
            centerOnly: true,
            showOriginal: false,
        ])
    }
}

// MARK: - Translator

final class SubtitleTranslator: NSObject, ObservableObject {
    static let shared = SubtitleTranslator()

    /// Hungarian text currently shown over the stream ("" = nothing).
    @Published private(set) var displayText: String = ""
    /// English text the current translation came from.
    @Published private(set) var originalText: String = ""
    /// Short status / error line (e.g. missing API key). "" = all good.
    @Published private(set) var statusText: String = ""

    // Sampling (touched from the decoder thread, guarded by `lock`)
    private let lock = NSLock()
    private var busy = false
    private var lastSample: CFAbsoluteTime = 0
    private var enabledCache = true
    private let sampleInterval: CFAbsoluteTime = 0.35

    // Recognition state (only touched on `workQueue`)
    private let workQueue = DispatchQueue(label: "hu.glossa.subtitle", qos: .userInitiated)
    private var lastSeenNorm = ""
    private var lastTranslatedNorm = ""
    private var lastNonEmptyTime: CFAbsoluteTime = 0
    private var shownSince: CFAbsoluteTime = 0
    private var hasShownText = false
    private var history: [String] = []
    private var cache: [String: String] = [:]
    private var requestSeq = 0
    private var errorShownAt: CFAbsoluteTime = 0

    // Speech (main thread only)
    private let synthesizer = AVSpeechSynthesizer()
    private var pendingUtterances = 0

    private override init() {
        super.init()
        SubtitleKeys.registerDefaults()
        enabledCache = UserDefaults.standard.bool(forKey: SubtitleKeys.enabled)
        synthesizer.delegate = self
        NotificationCenter.default.addObserver(
            self, selector: #selector(defaultsChanged),
            name: UserDefaults.didChangeNotification, object: nil)
    }

    @objc private func defaultsChanged() {
        let enabled = UserDefaults.standard.bool(forKey: SubtitleKeys.enabled)
        lock.lock()
        enabledCache = enabled
        lock.unlock()
        if !enabled { reset() }
    }

    /// Call when a new stream starts.
    func reset() {
        workQueue.async {
            self.lastSeenNorm = ""
            self.lastTranslatedNorm = ""
            self.hasShownText = false
            self.history.removeAll()
            self.requestSeq += 1
            DispatchQueue.main.async {
                self.displayText = ""
                self.originalText = ""
                self.statusText = ""
                if self.synthesizer.isSpeaking { self.synthesizer.stopSpeaking(at: .immediate) }
            }
        }
    }

    /// Called for every decoded video frame (decoder thread). Cheap when not sampling.
    func offer(_ pixelBuffer: CVPixelBuffer) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        guard enabledCache, !busy, now - lastSample >= sampleInterval else {
            lock.unlock()
            return
        }
        busy = true
        lastSample = now
        lock.unlock()

        // Holding the decoder's buffer for the short OCR is fine: the decoder pool has spares.
        workQueue.async { [weak self] in
            guard let self else { return }
            self.recognize(pixelBuffer)
            self.lock.lock()
            self.busy = false
            self.lock.unlock()
        }
    }

    // MARK: Text recognition

    private func recognize(_ pixelBuffer: CVPixelBuffer) {
        let defaults = UserDefaults.standard
        let regionTop = min(max(defaults.double(forKey: SubtitleKeys.regionTop), 0.2), 0.95)
        let centerOnly = defaults.bool(forKey: SubtitleKeys.centerOnly)

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        request.usesLanguageCorrection = true
        request.minimumTextHeight = 0.015
        // Vision coordinates: origin bottom-left, normalized. Band = bottom part of the picture.
        request.regionOfInterest = CGRect(x: 0.03, y: 0.01, width: 0.94, height: (1.0 - regionTop) - 0.01)

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return
        }

        let observations = (request.results ?? [])
        var lines: [(y: CGFloat, text: String)] = []
        for obs in observations {
            guard let candidate = obs.topCandidates(1).first, candidate.confidence >= 0.35 else { continue }
            let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard Self.looksLikeSubtitle(text) else { continue }
            // boundingBox is relative to the region of interest; subtitles are horizontally centred,
            // HUD elements (speed, ammo, map) usually sit in the corners.
            let box = obs.boundingBox
            if centerOnly {
                let midX = box.midX
                if midX < 0.22 || midX > 0.78 { continue }
            }
            lines.append((y: box.midY, text: text))
        }
        // Top line first.
        lines.sort { $0.y > $1.y }
        let english = lines.map { $0.text }.joined(separator: " ")
        handleRecognized(english)
    }

    private static func looksLikeSubtitle(_ text: String) -> Bool {
        let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }.count
        guard letters >= 4 else { return false }
        let ratio = Double(letters) / Double(max(text.count, 1))
        guard ratio >= 0.5 else { return false }
        // Single short word (e.g. "MAP", "Back") is almost always UI, not dialogue.
        let words = text.split(separator: " ")
        if words.count < 2 && letters < 8 { return false }
        return true
    }

    private static func normalize(_ text: String) -> String {
        String(text.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })
    }

    private func handleRecognized(_ english: String) {
        let now = CFAbsoluteTimeGetCurrent()
        let norm = Self.normalize(english)

        if norm.isEmpty {
            lastSeenNorm = ""
            // Clear the translation once the subtitle is gone for a while.
            if hasShownText, now - lastNonEmptyTime > 1.6, now - shownSince > 2.0 {
                hasShownText = false
                lastTranslatedNorm = ""
                DispatchQueue.main.async {
                    self.displayText = ""
                    self.originalText = ""
                }
            }
            return
        }
        lastNonEmptyTime = now

        // Only translate text that was read the same way on two samples in a row: skips
        // half-faded or still-typing subtitles and random OCR noise.
        let stable = Self.similarity(norm, lastSeenNorm) >= 0.9
        lastSeenNorm = norm
        guard stable else { return }

        // Same subtitle as the one already shown.
        if !lastTranslatedNorm.isEmpty, Self.similarity(norm, lastTranslatedNorm) >= 0.85 { return }
        lastTranslatedNorm = norm

        if let cached = cache[norm] {
            publish(hungarian: cached, english: english)
            return
        }
        translate(english, norm: norm)
    }

    // MARK: Translation

    private func translate(_ english: String, norm: String) {
        let defaults = UserDefaults.standard
        let provider = SubtitleProvider(rawValue: defaults.string(forKey: SubtitleKeys.provider) ?? "") ?? .claude
        let context = history.suffix(3).joined(separator: "\n")
        requestSeq += 1
        let seq = requestSeq

        let completion: (Result<String, Error>) -> Void = { [weak self] result in
            guard let self else { return }
            self.workQueue.async {
                switch result {
                case .success(let hungarian):
                    let clean = hungarian.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !clean.isEmpty else { return }
                    self.cache[norm] = clean
                    if self.cache.count > 400 { self.cache.removeAll() }
                    self.history.append(english)
                    if self.history.count > 6 { self.history.removeFirst() }
                    // Drop answers that arrive after a newer subtitle was already requested.
                    guard seq == self.requestSeq else { return }
                    self.publish(hungarian: clean, english: english)
                case .failure(let error):
                    self.lastTranslatedNorm = "" // retry this line on the next sample
                    self.showError(error.localizedDescription)
                }
            }
        }

        switch provider {
        case .deepl:
            let key = (defaults.string(forKey: SubtitleKeys.deeplKey) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                lastTranslatedNorm = ""
                showError("Hiányzik a DeepL API-kulcs (Beállítások → Magyar feliratfordítás)")
                return
            }
            Self.translateDeepL(english, context: context, key: key, completion: completion)
        case .claude:
            let key = (defaults.string(forKey: SubtitleKeys.claudeKey) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else {
                lastTranslatedNorm = ""
                showError("Hiányzik a Claude API-kulcs (Beállítások → Magyar feliratfordítás)")
                return
            }
            var model = (defaults.string(forKey: SubtitleKeys.claudeModel) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if model.isEmpty { model = SubtitleKeys.defaultClaudeModel }
            Self.translateClaude(english, context: context, key: key, model: model, completion: completion)
        }
    }

    private struct TranslateError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private static func translateDeepL(_ text: String, context: String, key: String,
                                       completion: @escaping (Result<String, Error>) -> Void) {
        // Free keys end in ":fx" and use the api-free host.
        let host = key.hasSuffix(":fx") ? "https://api-free.deepl.com" : "https://api.deepl.com"
        guard let url = URL(string: host + "/v2/translate") else { return }
        var req = URLRequest(url: url, timeoutInterval: 8)
        req.httpMethod = "POST"
        req.setValue("DeepL-Auth-Key \(key)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var body: [String: Any] = [
            "text": [text],
            "source_lang": "EN",
            "target_lang": "HU",
        ]
        if !context.isEmpty { body["context"] = context }
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)

        URLSession.shared.dataTask(with: req) { data, response, error in
            if let error {
                completion(.failure(TranslateError(message: "Fordítási hiba: \(error.localizedDescription)")))
                return
            }
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200, let data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let translations = json["translations"] as? [[String: Any]],
                  let first = translations.first?["text"] as? String else {
                let msg: String
                switch status {
                case 403: msg = "DeepL: hibás API-kulcs"
                case 456: msg = "DeepL: elfogyott a havi ingyenes keret"
                case 429: msg = "DeepL: túl sok kérés, várj egy kicsit"
                default: msg = "DeepL hiba (\(status))"
                }
                completion(.failure(TranslateError(message: msg)))
                return
            }
            completion(.success(first))
        }.resume()
    }

    private static func translateClaude(_ text: String, context: String, key: String, model: String,
                                        completion: @escaping (Result<String, Error>) -> Void) {
        guard let url = URL(string: "https://api.anthropic.com/v1/messages") else { return }
        var req = URLRequest(url: url, timeoutInterval: 10)
        req.httpMethod = "POST"
        req.setValue(key, forHTTPHeaderField: "x-api-key")
        req.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        req.setValue("application/json", forHTTPHeaderField: "content-type")

        let system = """
        Videojáték angol feliratait fordítod élőben magyarra. A feliratot szövegfelismerés olvasta be, \
        ezért lehetnek benne apró elírások: javítsd őket értelemszerűen. Természetes, beszélt magyar \
        nyelven fordíts, a játék hangulatához illően. A neveket ne fordítsd le. \
        Ha a sor elején beszélő neve áll (pl. "ELLIE:"), azt hagyd meg. \
        CSAK a magyar fordítást írd ki, semmi mást: se magyarázatot, se idézőjelet.
        """
        var userText = ""
        if !context.isEmpty {
            userText += "Előző feliratok (csak szövegkörnyezet, ne fordítsd):\n\(context)\n\n"
        }
        userText += "Fordítandó felirat:\n\(text)"

        let body: [String: Any] = [
            "model": model,
            "max_tokens": 400,
            "system": system,
            "messages": [["role": "user", "content": userText]],
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)

        URLSession.shared.dataTask(with: req) { data, response, error in
            if let error {
                completion(.failure(TranslateError(message: "Fordítási hiba: \(error.localizedDescription)")))
                return
            }
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200, let data,
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let content = json["content"] as? [[String: Any]] else {
                var msg = "Claude hiba (\(status))"
                if status == 401 { msg = "Claude: hibás API-kulcs" }
                if status == 404 { msg = "Claude: ismeretlen modellnév" }
                if status == 429 { msg = "Claude: túl sok kérés, várj egy kicsit" }
                if let data, let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let err = json["error"] as? [String: Any], let m = err["message"] as? String, status != 401 {
                    msg += ": \(m)"
                }
                completion(.failure(TranslateError(message: msg)))
                return
            }
            let out = content.compactMap { $0["text"] as? String }.joined()
            completion(.success(out))
        }.resume()
    }

    // MARK: Output

    private func publish(hungarian: String, english: String) {
        hasShownText = true
        shownSince = CFAbsoluteTimeGetCurrent()
        DispatchQueue.main.async {
            self.displayText = hungarian
            self.originalText = english
            if !self.statusText.isEmpty { self.statusText = "" }
            if UserDefaults.standard.bool(forKey: SubtitleKeys.speak) {
                self.speak(hungarian)
            }
        }
    }

    private func showError(_ message: String) {
        let now = CFAbsoluteTimeGetCurrent()
        DispatchQueue.main.async {
            self.statusText = message
        }
        errorShownAt = now
        // Hide the error after a few seconds unless it happens again.
        workQueue.asyncAfter(deadline: .now() + 6) { [weak self] in
            guard let self, self.errorShownAt == now else { return }
            DispatchQueue.main.async { self.statusText = "" }
        }
    }

    private func speak(_ text: String) {
        // Never fall far behind the dialogue: if two lines are already waiting, skip ahead.
        if pendingUtterances >= 2 {
            synthesizer.stopSpeaking(at: .word)
            pendingUtterances = 0
        }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "hu-HU")
        let rate = UserDefaults.standard.double(forKey: SubtitleKeys.speechRate)
        utterance.rate = Float(min(max(rate, 0.3), 0.7))
        pendingUtterances += 1
        synthesizer.speak(utterance)
    }

    // MARK: Helpers

    /// 0…1 similarity based on edit distance.
    static func similarity(_ a: String, _ b: String) -> Double {
        if a == b { return 1 }
        if a.isEmpty || b.isEmpty { return 0 }
        let x = Array(a.utf8), y = Array(b.utf8)
        var prev = Array(0...y.count)
        var cur = [Int](repeating: 0, count: y.count + 1)
        for i in 1...x.count {
            cur[0] = i
            for j in 1...y.count {
                let cost = x[i - 1] == y[j - 1] ? 0 : 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            swap(&prev, &cur)
        }
        let dist = prev[y.count]
        return 1.0 - Double(dist) / Double(max(x.count, y.count))
    }
}

extension SubtitleTranslator: AVSpeechSynthesizerDelegate {
    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.pendingUtterances = max(0, self.pendingUtterances - 1) }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.pendingUtterances = max(0, self.pendingUtterances - 1) }
    }
}

// MARK: - Overlay shown over the stream

struct SubtitleOverlayView: View {
    @ObservedObject private var translator = SubtitleTranslator.shared
    @AppStorage(SubtitleKeys.enabled) private var enabled = true
    @AppStorage(SubtitleKeys.position) private var position = SubtitleOverlayPosition.bottom.rawValue
    @AppStorage(SubtitleKeys.fontSize) private var fontSize = 20.0
    @AppStorage(SubtitleKeys.showOriginal) private var showOriginal = false

    var body: some View {
        VStack(spacing: 6) {
            if position == SubtitleOverlayPosition.bottom.rawValue { Spacer() }

            if enabled, !translator.statusText.isEmpty {
                Text(translator.statusText)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.yellow)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(Color.black.opacity(0.7))
                    .cornerRadius(6)
            }

            if enabled, !translator.displayText.isEmpty {
                VStack(spacing: 3) {
                    if showOriginal {
                        Text(translator.originalText)
                            .font(.system(size: max(11, fontSize * 0.6)))
                            .foregroundColor(.white.opacity(0.7))
                    }
                    Text(translator.displayText)
                        .font(.system(size: fontSize, weight: .semibold))
                        .foregroundColor(.white)
                        .shadow(color: .black, radius: 2)
                }
                .multilineTextAlignment(.center)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.black.opacity(0.72))
                .cornerRadius(10)
                .padding(.horizontal, 40)
                .transition(.opacity)
            }

            if position != SubtitleOverlayPosition.bottom.rawValue { Spacer() }
        }
        .padding(.vertical, 18)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .animation(.easeInOut(duration: 0.15), value: translator.displayText)
        .allowsHitTesting(false)
    }
}

// MARK: - Settings screen

struct SubtitleSettingsView: View {
    @AppStorage(SubtitleKeys.enabled) private var enabled = true
    @AppStorage(SubtitleKeys.provider) private var provider = SubtitleProvider.claude.rawValue
    @AppStorage(SubtitleKeys.deeplKey) private var deeplKey = ""
    @AppStorage(SubtitleKeys.claudeKey) private var claudeKey = ""
    @AppStorage(SubtitleKeys.claudeModel) private var claudeModel = SubtitleKeys.defaultClaudeModel
    @AppStorage(SubtitleKeys.speak) private var speak = false
    @AppStorage(SubtitleKeys.speechRate) private var speechRate = 0.52
    @AppStorage(SubtitleKeys.position) private var position = SubtitleOverlayPosition.bottom.rawValue
    @AppStorage(SubtitleKeys.fontSize) private var fontSize = 20.0
    @AppStorage(SubtitleKeys.regionTop) private var regionTop = 0.62
    @AppStorage(SubtitleKeys.centerOnly) private var centerOnly = true
    @AppStorage(SubtitleKeys.showOriginal) private var showOriginal = false

    @State private var testResult = ""
    @State private var testSynth = AVSpeechSynthesizer()

    var body: some View {
        Form {
            Section {
                Toggle("Feliratfordítás bekapcsolva", isOn: $enabled)
            } footer: {
                Text("Kapcsold be a játékban az angol feliratot. A program kiolvassa, magyarra fordítja és a játék fölé írja.")
            }

            Section {
                Picker("Szolgáltató", selection: $provider) {
                    ForEach(SubtitleProvider.allCases) { p in
                        Text(p.title).tag(p.rawValue)
                    }
                }
                if provider == SubtitleProvider.deepl.rawValue {
                    SecureField("DeepL API-kulcs", text: $deeplKey)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } else {
                    SecureField("Claude API-kulcs (sk-ant-…)", text: $claudeKey)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Modell", text: $claudeModel)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                }
            } header: {
                Text("Fordítás")
            } footer: {
                if provider == SubtitleProvider.deepl.rawValue {
                    Text("Ingyenes kulcs: deepl.com → API → „DeepL API Free” (havi 500 000 karakter ingyen). A kulcs „:fx”-re végződik.")
                } else {
                    Text("Kulcs: console.anthropic.com → API Keys. Fizetős, de nagyon olcsó; jobban kezeli a szlenget és az elírásokat.")
                }
            }

            Section {
                Picker("Hely", selection: $position) {
                    ForEach(SubtitleOverlayPosition.allCases) { p in
                        Text(p.title).tag(p.rawValue)
                    }
                }
                VStack(alignment: .leading) {
                    Text(verbatim: "Betűméret: \(Int(fontSize))")
                    Slider(value: $fontSize, in: 14...34, step: 1)
                }
                Toggle("Angol eredeti is látszódjon", isOn: $showOriginal)
            } header: {
                Text("Megjelenítés")
            }

            Section {
                Toggle("Magyar felolvasás", isOn: $speak)
                if speak {
                    VStack(alignment: .leading) {
                        Text("Beszéd sebessége")
                        Slider(value: $speechRate, in: 0.35...0.65)
                    }
                    Button("Hang kipróbálása") {
                        let u = AVSpeechUtterance(string: "Szia! Így fogom felolvasni a feliratokat.")
                        u.voice = AVSpeechSynthesisVoice(language: "hu-HU")
                        u.rate = Float(speechRate)
                        testSynth.speak(u)
                    }
                }
            } header: {
                Text("Felolvasás")
            } footer: {
                Text("Szebb hanghoz: iPhone Beállítások → Kisegítő lehetőségek → Felolvasott tartalom → Hangok → Magyar → töltsd le a „Fejlett” hangot.")
            }

            Section {
                VStack(alignment: .leading) {
                    Text(verbatim: "Feliratsáv: a kép alsó \(Int((1 - regionTop) * 100))%-a")
                    Slider(value: $regionTop, in: 0.4...0.85)
                }
                Toggle("Csak a kép közepén lévő szöveg", isOn: $centerOnly)
            } header: {
                Text("Felismerés")
            } footer: {
                Text("Ha a felirat nem a kép alján van, növeld a sávot. A „csak közép” kiszűri a sarkokban lévő kijelzőket (sebesség, lőszer stb.).")
            }

            Section {
                Button("Fordítás tesztelése") { runTest() }
                if !testResult.isEmpty {
                    Text(testResult).font(.callout)
                }
            }
        }
        .navigationTitle("Magyar feliratfordítás")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func runTest() {
        testResult = "Fordítás…"
        SubtitleTranslator.testTranslate("We need to get out of here before they find us.") { result in
            DispatchQueue.main.async { testResult = result }
        }
    }
}

extension SubtitleTranslator {
    /// One-off translation used by the settings screen's test button.
    static func testTranslate(_ text: String, completion: @escaping (String) -> Void) {
        let defaults = UserDefaults.standard
        let provider = SubtitleProvider(rawValue: defaults.string(forKey: SubtitleKeys.provider) ?? "") ?? .claude
        let handle: (Result<String, Error>) -> Void = { result in
            switch result {
            case .success(let hu): completion("✅ \(text)\n→ \(hu)")
            case .failure(let err): completion("❌ \(err.localizedDescription)")
            }
        }
        switch provider {
        case .deepl:
            let key = (defaults.string(forKey: SubtitleKeys.deeplKey) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if key.isEmpty { completion("❌ Előbb írd be a DeepL API-kulcsot."); return }
            translateDeepL(text, context: "", key: key, completion: handle)
        case .claude:
            let key = (defaults.string(forKey: SubtitleKeys.claudeKey) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if key.isEmpty { completion("❌ Előbb írd be a Claude API-kulcsot."); return }
            var model = (defaults.string(forKey: SubtitleKeys.claudeModel) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if model.isEmpty { model = SubtitleKeys.defaultClaudeModel }
            translateClaude(text, context: "", key: key, model: model, completion: handle)
        }
    }
}
