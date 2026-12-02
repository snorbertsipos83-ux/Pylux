// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Magyar feliratfordítás (Hungarian live subtitle translation).
//
// Reads the English subtitles from the decoded Remote Play video frames with Apple's on-device
// text recognition (Vision), translates them to Hungarian (Claude or DeepL) and shows them over the
// stream. It can read the translation aloud with a female or a male voice (iPhone voice or
// ElevenLabs): who is speaking is decided from the speaker name in the subtitle, Claude's guess from
// the context, and the pitch of the voice in the game audio (PyluxVoicePitch).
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
    case claude
    case deepl

    var id: String { rawValue }

    var title: String {
        switch self {
        case .claude: return "Claude (Anthropic)"
        case .deepl: return "DeepL (ingyenes kulccsal)"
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

enum SpeechEngine: String, CaseIterable, Identifiable {
    case ios
    case elevenlabs

    var id: String { rawValue }

    var title: String {
        switch self {
        case .ios: return "iPhone hangja (ingyenes)"
        case .elevenlabs: return "ElevenLabs (női + férfi hang)"
        }
    }
}

enum SpeakerGender: String {
    case male
    case female
    case unknown

    var symbol: String {
        switch self {
        case .male: return "♂"
        case .female: return "♀"
        case .unknown: return ""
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
    static let showSpeaker = "glossa.showSpeaker"
    static let speechEngine = "glossa.speechEngine"
    static let elevenKey = "glossa.elevenKey"
    static let elevenModel = "glossa.elevenModel"
    static let femaleVoice = "glossa.femaleVoice"
    static let maleVoice = "glossa.maleVoice"
    static let unknownGender = "glossa.unknownGender"
    static let usePitch = "glossa.usePitch"

    static let defaultClaudeModel = "claude-haiku-5-5"
    static let defaultElevenModel = "eleven_flash_v2_5"
    /// "Vivianna - Sweet and Conversational" (Hungarian, female) from the ElevenLabs voice library.
    static let defaultFemaleVoice = "9QppwToemG29A6UTSbwz"
    /// "Gábor - Warm, Natural and Confident" (Hungarian, male).
    static let defaultMaleVoice = "7B7mSWflzRSaO1yGeJH6"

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
            showSpeaker: true,
            speechEngine: SpeechEngine.ios.rawValue,
            elevenModel: defaultElevenModel,
            femaleVoice: defaultFemaleVoice,
            maleVoice: defaultMaleVoice,
            unknownGender: SpeakerGender.male.rawValue,
            usePitch: true,
        ])
    }

    static func string(_ key: String) -> String {
        (UserDefaults.standard.string(forKey: key) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

// MARK: - Translator

final class SubtitleTranslator: NSObject, ObservableObject {
    static let shared = SubtitleTranslator()

    /// Hungarian text currently shown over the stream ("" = nothing).
    @Published private(set) var displayText: String = ""
    /// English text the current translation came from.
    @Published private(set) var originalText: String = ""
    /// Who is speaking the current line (as far as we can tell).
    @Published private(set) var displayGender: SpeakerGender = .unknown
    /// Short status / error line (e.g. missing API key). "" = all good.
    @Published private(set) var statusText: String = ""

    struct Translation {
        var text: String
        var speaker: String?
        var gender: SpeakerGender
    }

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
    private var cache: [String: Translation] = [:]
    /// Speaker name (lowercased) → gender, learned during the session so a character keeps one voice.
    private var speakers: [String: SpeakerGender] = [:]
    private var requestSeq = 0
    private var errorShownAt: CFAbsoluteTime = 0

    // Speech (main thread only)
    private let synthesizer = AVSpeechSynthesizer()
    private var pendingUtterances = 0
    private var audioPlayer: AVAudioPlayer?
    private var pendingAudio: Data?
    private var speechSeq = 0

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
        let changed = enabledCache != enabled
        enabledCache = enabled
        lock.unlock()
        if changed && !enabled { reset() }
    }

    /// Call when a new stream starts.
    func reset() {
        workQueue.async {
            self.lastSeenNorm = ""
            self.lastTranslatedNorm = ""
            self.hasShownText = false
            self.history.removeAll()
            self.speakers.removeAll()
            self.requestSeq += 1
            DispatchQueue.main.async {
                self.displayText = ""
                self.originalText = ""
                self.displayGender = .unknown
                self.statusText = ""
                self.stopSpeaking()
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
        // Hungarian-only accents mean the text is already Hungarian (console menus etc.).
        if text.rangeOfCharacter(from: CharacterSet(charactersIn: "őűŐŰ")) != nil { return false }
        return true
    }

    private static func normalize(_ text: String) -> String {
        String(text.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })
    }

    /// "JASON: Let's go." → "JASON"
    private static func speakerLabel(in text: String) -> String? {
        guard let colon = text.firstIndex(of: ":") else { return nil }
        let name = text[..<colon].trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, name.count <= 24, name.split(separator: " ").count <= 3,
              name.unicodeScalars.allSatisfy({ CharacterSet.letters.contains($0) || $0 == " " || $0 == "." || $0 == "'" || $0 == "-" })
        else { return nil }
        return name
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
                    self.displayGender = .unknown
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

        let pitch = currentPitchHint()

        if let cached = cache[norm] {
            publish(cached, english: english, pitch: pitch)
            return
        }
        translate(english, norm: norm, pitch: pitch)
    }

    // MARK: Who is speaking

    struct PitchHint {
        var hz: Float
        var gender: SpeakerGender
    }

    /// Pitch of the voice in the last ~2.5 s of game audio (the subtitle is usually being spoken now).
    private func currentPitchHint() -> PitchHint {
        guard UserDefaults.standard.bool(forKey: SubtitleKeys.usePitch) else {
            return PitchHint(hz: 0, gender: .unknown)
        }
        var voiced: Float = 0
        let hz = pylux_voice_pitch_estimate(2.5, &voiced)
        var gender: SpeakerGender = .unknown
        if hz > 0 && voiced >= 0.12 {
            if hz < 160 { gender = .male }
            else if hz > 180 { gender = .female }
        }
        return PitchHint(hz: hz, gender: gender)
    }

    /// Final decision: a known character keeps its voice; otherwise Claude's guess, then the pitch.
    private func resolveGender(_ t: Translation, english: String, pitch: PitchHint) -> SpeakerGender {
        let name = (t.speaker ?? Self.speakerLabel(in: english))?.lowercased()
        if let name, let known = speakers[name], known != .unknown {
            return known
        }
        var gender = t.gender
        if gender == .unknown { gender = pitch.gender }
        if let name, gender != .unknown {
            speakers[name] = gender
        }
        if gender == .unknown {
            gender = SpeakerGender(rawValue: SubtitleKeys.string(SubtitleKeys.unknownGender)) ?? .male
        }
        return gender
    }

    // MARK: Translation

    private func translate(_ english: String, norm: String, pitch: PitchHint) {
        let provider = SubtitleProvider(rawValue: SubtitleKeys.string(SubtitleKeys.provider)) ?? .claude
        let context = history.suffix(3).joined(separator: "\n")
        requestSeq += 1
        let seq = requestSeq

        let completion: (Result<Translation, Error>) -> Void = { [weak self] result in
            guard let self else { return }
            self.workQueue.async {
                switch result {
                case .success(var t):
                    t.text = t.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !t.text.isEmpty else { return }
                    self.cache[norm] = t
                    if self.cache.count > 400 { self.cache.removeAll() }
                    self.history.append(english)
                    if self.history.count > 6 { self.history.removeFirst() }
                    // Drop answers that arrive after a newer subtitle was already requested.
                    guard seq == self.requestSeq else { return }
                    self.publish(t, english: english, pitch: pitch)
                case .failure(let error):
                    self.lastTranslatedNorm = "" // retry this line on the next sample
                    self.showError(error.localizedDescription)
                }
            }
        }

        switch provider {
        case .deepl:
            let key = SubtitleKeys.string(SubtitleKeys.deeplKey)
            guard !key.isEmpty else {
                lastTranslatedNorm = ""
                showError("Hiányzik a DeepL API-kulcs (Beállítások → Magyar feliratfordítás)")
                return
            }
            Self.translateDeepL(english, context: context, key: key) { result in
                completion(result.map { Translation(text: $0, speaker: nil, gender: .unknown) })
            }
        case .claude:
            let key = SubtitleKeys.string(SubtitleKeys.claudeKey)
            guard !key.isEmpty else {
                lastTranslatedNorm = ""
                showError("Hiányzik a Claude API-kulcs (Beállítások → Magyar feliratfordítás)")
                return
            }
            var model = SubtitleKeys.string(SubtitleKeys.claudeModel)
            if model.isEmpty { model = SubtitleKeys.defaultClaudeModel }
            let known = speakers.map { "\($0.key): \($0.value == .female ? "nő" : "férfi")" }
                .sorted().joined(separator: ", ")
            Self.translateClaude(english, context: context, knownSpeakers: known, pitch: pitch,
                                 key: key, model: model, completion: completion)
        }
    }

    private struct TranslateError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    fileprivate static func translateDeepL(_ text: String, context: String, key: String,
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

    fileprivate static func translateClaude(_ text: String, context: String, knownSpeakers: String,
                                            pitch: PitchHint, key: String, model: String,
                                            completion: @escaping (Result<Translation, Error>) -> Void) {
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
        Ha a sor elején beszélő neve áll (pl. "JASON:"), azt a fordításban hagyd meg.
        Azt is döntsd el, hogy a sort valószínűleg férfi vagy nő mondja: a beszélő nevéből, a \
        szövegből és a szövegkörnyezetből, és vedd figyelembe a hangmagasság-mérést is, ha van \
        (85–160 Hz inkább férfi, 180 Hz fölött inkább nő; a zene és a zajok miatt ez csak tájékoztató). \
        Ha nem lehet eldönteni, írd azt, hogy "ismeretlen".
        Válaszolj KIZÁRÓLAG egyetlen JSON-objektummal, semmi mással: \
        {"hu": "a magyar fordítás", "beszelo": "a beszélő neve vagy null", "nem": "ferfi" vagy "no" vagy "ismeretlen"}
        """
        var userText = ""
        if !knownSpeakers.isEmpty {
            userText += "Eddig ismert szereplők: \(knownSpeakers)\n\n"
        }
        if !context.isEmpty {
            userText += "Előző feliratok (csak szövegkörnyezet, ne fordítsd):\n\(context)\n\n"
        }
        if pitch.hz > 0 {
            userText += "Hangmagasság-mérés a játék hangjából: kb. \(Int(pitch.hz)) Hz\n\n"
        }
        userText += "Fordítandó felirat:\n\(text)"

        let body: [String: Any] = [
            "model": model,
            "max_tokens": 500,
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
            completion(.success(parseClaudeAnswer(out)))
        }.resume()
    }

    /// Parses {"hu": …, "beszelo": …, "nem": …}; falls back to the raw text if it isn't JSON.
    static func parseClaudeAnswer(_ raw: String) -> Translation {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let start = trimmed.firstIndex(of: "{"), let end = trimmed.lastIndex(of: "}"), start < end,
           let data = String(trimmed[start...end]).data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let hu = obj["hu"] as? String {
            let speaker = (obj["beszelo"] as? String).flatMap { s -> String? in
                let v = s.trimmingCharacters(in: .whitespaces)
                return v.isEmpty || v.lowercased() == "null" ? nil : v
            }
            let nem = ((obj["nem"] as? String) ?? "").lowercased()
            let gender: SpeakerGender
            if nem.hasPrefix("f") { gender = .male }
            else if nem == "no" || nem == "nő" || nem.hasPrefix("n") { gender = .female }
            else { gender = .unknown }
            return Translation(text: hu, speaker: speaker, gender: gender)
        }
        return Translation(text: trimmed, speaker: nil, gender: .unknown)
    }

    // MARK: Output

    private func publish(_ t: Translation, english: String, pitch: PitchHint) {
        // Text that is already Hungarian (e.g. a console menu) needs no subtitle.
        if Self.normalize(t.text) == Self.normalize(english) { return }
        let gender = resolveGender(t, english: english, pitch: pitch)
        hasShownText = true
        shownSince = CFAbsoluteTimeGetCurrent()
        DispatchQueue.main.async {
            self.displayText = t.text
            self.originalText = english
            self.displayGender = gender
            if !self.statusText.isEmpty { self.statusText = "" }
            if UserDefaults.standard.bool(forKey: SubtitleKeys.speak) {
                self.speak(t.text, gender: gender)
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

    // MARK: Speech (main thread)

    private func stopSpeaking() {
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
        pendingUtterances = 0
        audioPlayer?.stop()
        audioPlayer = nil
        pendingAudio = nil
        speechSeq += 1
    }

    private func speak(_ text: String, gender: SpeakerGender) {
        let engine = SpeechEngine(rawValue: SubtitleKeys.string(SubtitleKeys.speechEngine)) ?? .ios
        if engine == .elevenlabs, !SubtitleKeys.string(SubtitleKeys.elevenKey).isEmpty {
            speakElevenLabs(text, gender: gender)
        } else {
            speakSystem(text, gender: gender)
        }
    }

    /// iPhone voice. Hungarian usually has only a female voice installed, so a male line is read
    /// with a male Hungarian voice if one exists, otherwise with a lower pitch.
    private func speakSystem(_ text: String, gender: SpeakerGender) {
        // Never fall far behind the dialogue: if two lines are already waiting, skip ahead.
        if pendingUtterances >= 2 {
            synthesizer.stopSpeaking(at: .word)
            pendingUtterances = 0
        }
        let utterance = AVSpeechUtterance(string: text)
        let (voice, isRealGender) = Self.systemVoice(for: gender)
        utterance.voice = voice
        if gender == .male && !isRealGender {
            utterance.pitchMultiplier = 0.72
        } else if gender == .female && !isRealGender {
            utterance.pitchMultiplier = 1.15
        }
        let rate = UserDefaults.standard.double(forKey: SubtitleKeys.speechRate)
        utterance.rate = Float(min(max(rate, 0.3), 0.7))
        pendingUtterances += 1
        synthesizer.speak(utterance)
    }

    static func systemVoice(for gender: SpeakerGender) -> (AVSpeechSynthesisVoice?, Bool) {
        let hungarian = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix("hu") }
        let want: AVSpeechSynthesisVoiceGender = gender == .male ? .male : .female
        // Prefer the best quality voice of the right gender.
        let matching = hungarian.filter { $0.gender == want }
            .sorted { $0.quality.rawValue > $1.quality.rawValue }
        if gender != .unknown, let v = matching.first { return (v, true) }
        let best = hungarian.sorted { $0.quality.rawValue > $1.quality.rawValue }.first
        return (best ?? AVSpeechSynthesisVoice(language: "hu-HU"), false)
    }

    private func speakElevenLabs(_ text: String, gender: SpeakerGender) {
        let key = SubtitleKeys.string(SubtitleKeys.elevenKey)
        var voice = SubtitleKeys.string(gender == .female ? SubtitleKeys.femaleVoice : SubtitleKeys.maleVoice)
        if voice.isEmpty { voice = gender == .female ? SubtitleKeys.defaultFemaleVoice : SubtitleKeys.defaultMaleVoice }
        var model = SubtitleKeys.string(SubtitleKeys.elevenModel)
        if model.isEmpty { model = SubtitleKeys.defaultElevenModel }
        let rate = UserDefaults.standard.double(forKey: SubtitleKeys.speechRate)
        speechSeq += 1
        let seq = speechSeq

        Self.fetchElevenLabs(text, voice: voice, model: model, key: key, rate: rate) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let audio):
                    // Skip audio for a line that was already replaced by a newer one twice over.
                    guard seq >= self.speechSeq - 1 else { return }
                    self.enqueueAudio(audio)
                case .failure(let error):
                    self.statusText = error.localizedDescription
                    // Fall back to the iPhone voice so the line is still heard.
                    self.speakSystem(text, gender: gender)
                }
            }
        }
    }

    static func fetchElevenLabs(_ text: String, voice: String, model: String, key: String, rate: Double,
                                completion: @escaping (Result<Data, Error>) -> Void) {
        var comps = URLComponents(string: "https://api.elevenlabs.io/v1/text-to-speech/\(voice)")
        comps?.queryItems = [URLQueryItem(name: "output_format", value: "mp3_44100_128")]
        guard let url = comps?.url else { return }
        var req = URLRequest(url: url, timeoutInterval: 12)
        req.httpMethod = "POST"
        req.setValue(key, forHTTPHeaderField: "xi-api-key")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("audio/mpeg", forHTTPHeaderField: "Accept")
        // Slider 0.35…0.65 → ElevenLabs speed 0.85…1.15
        let speed = min(max(0.85 + (rate - 0.35) * 1.0, 0.7), 1.2)
        let body: [String: Any] = [
            "text": text,
            "model_id": model,
            "language_code": "hu",
            "voice_settings": ["stability": 0.45, "similarity_boost": 0.8, "speed": speed],
        ]
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)

        URLSession.shared.dataTask(with: req) { data, response, error in
            if let error {
                completion(.failure(TranslateError(message: "ElevenLabs hiba: \(error.localizedDescription)")))
                return
            }
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            guard status == 200, let data, !data.isEmpty else {
                var msg = "ElevenLabs hiba (\(status))"
                if status == 401 { msg = "ElevenLabs: hibás API-kulcs vagy elfogyott a keret" }
                if status == 404 { msg = "ElevenLabs: ismeretlen hang-azonosító – add hozzá a hangot a saját hangjaidhoz" }
                if status == 429 { msg = "ElevenLabs: túl sok kérés, várj egy kicsit" }
                if let data, let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let detail = json["detail"] as? [String: Any], let m = detail["message"] as? String {
                    msg += ": \(m)"
                }
                completion(.failure(TranslateError(message: msg)))
                return
            }
            completion(.success(data))
        }.resume()
    }

    /// One line plays at a time; while it plays only the newest waiting line is kept.
    private func enqueueAudio(_ data: Data) {
        if let player = audioPlayer, player.isPlaying {
            pendingAudio = data
            return
        }
        playAudio(data)
    }

    private func playAudio(_ data: Data) {
        do {
            let player = try AVAudioPlayer(data: data)
            player.delegate = self
            player.volume = 1.0
            audioPlayer = player
            player.play()
        } catch {
            statusText = "Nem sikerült lejátszani a hangot"
        }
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

extension SubtitleTranslator: AVAudioPlayerDelegate {
    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        DispatchQueue.main.async {
            if let next = self.pendingAudio {
                self.pendingAudio = nil
                self.playAudio(next)
            } else {
                self.audioPlayer = nil
            }
        }
    }
}

// MARK: - Overlay shown over the stream

struct SubtitleOverlayView: View {
    @ObservedObject private var translator = SubtitleTranslator.shared
    @AppStorage(SubtitleKeys.enabled) private var enabled = true
    @AppStorage(SubtitleKeys.position) private var position = SubtitleOverlayPosition.bottom.rawValue
    @AppStorage(SubtitleKeys.fontSize) private var fontSize = 20.0
    @AppStorage(SubtitleKeys.showOriginal) private var showOriginal = false
    @AppStorage(SubtitleKeys.showSpeaker) private var showSpeaker = true

    private var genderColor: Color {
        switch translator.displayGender {
        case .male: return Color(red: 0.55, green: 0.78, blue: 1.0)
        case .female: return Color(red: 1.0, green: 0.62, blue: 0.82)
        case .unknown: return .white
        }
    }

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
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        if showSpeaker, translator.displayGender != .unknown {
                            Text(translator.displayGender.symbol)
                                .font(.system(size: fontSize * 0.85, weight: .bold))
                                .foregroundColor(genderColor)
                        }
                        Text(translator.displayText)
                            .font(.system(size: fontSize, weight: .semibold))
                            .foregroundColor(.white)
                            .shadow(color: .black, radius: 2)
                    }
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
    @AppStorage(SubtitleKeys.speechEngine) private var speechEngine = SpeechEngine.ios.rawValue
    @AppStorage(SubtitleKeys.elevenKey) private var elevenKey = ""
    @AppStorage(SubtitleKeys.elevenModel) private var elevenModel = SubtitleKeys.defaultElevenModel
    @AppStorage(SubtitleKeys.femaleVoice) private var femaleVoice = SubtitleKeys.defaultFemaleVoice
    @AppStorage(SubtitleKeys.maleVoice) private var maleVoice = SubtitleKeys.defaultMaleVoice
    @AppStorage(SubtitleKeys.unknownGender) private var unknownGender = SpeakerGender.male.rawValue
    @AppStorage(SubtitleKeys.usePitch) private var usePitch = true
    @AppStorage(SubtitleKeys.position) private var position = SubtitleOverlayPosition.bottom.rawValue
    @AppStorage(SubtitleKeys.fontSize) private var fontSize = 20.0
    @AppStorage(SubtitleKeys.regionTop) private var regionTop = 0.62
    @AppStorage(SubtitleKeys.centerOnly) private var centerOnly = true
    @AppStorage(SubtitleKeys.showOriginal) private var showOriginal = false
    @AppStorage(SubtitleKeys.showSpeaker) private var showSpeaker = true

    @State private var testResult = ""
    @State private var voiceTestResult = ""
    @State private var testSynth = AVSpeechSynthesizer()
    @State private var testPlayer: AVAudioPlayer?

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
                Button("Fordítás tesztelése") { runTest() }
                if !testResult.isEmpty {
                    Text(verbatim: testResult).font(.callout)
                }
            } header: {
                Text("Fordítás")
            } footer: {
                if provider == SubtitleProvider.deepl.rawValue {
                    Text("Ingyenes kulcs: deepl.com → API → „DeepL API Free”. A DeepL nem tudja megmondani, ki beszél, ilyenkor csak a hangmagasság dönt.")
                } else {
                    Text("Kulcs: console.anthropic.com → API Keys. A Claude a fordítás mellett azt is eldönti, férfi vagy nő beszél.")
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
                Toggle("Beszélő jelölése (♂ / ♀)", isOn: $showSpeaker)
                Toggle("Angol eredeti is látszódjon", isOn: $showOriginal)
            } header: {
                Text("Megjelenítés")
            }

            Section {
                Toggle("Magyar felolvasás", isOn: $speak)
                if speak {
                    Picker("Hang", selection: $speechEngine) {
                        ForEach(SpeechEngine.allCases) { e in
                            Text(e.title).tag(e.rawValue)
                        }
                    }
                    if speechEngine == SpeechEngine.elevenlabs.rawValue {
                        SecureField("ElevenLabs API-kulcs", text: $elevenKey)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        TextField("Női hang azonosítója", text: $femaleVoice)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        TextField("Férfi hang azonosítója", text: $maleVoice)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        TextField("Modell", text: $elevenModel)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                    }
                    Picker("Ha nem tudni, ki beszél", selection: $unknownGender) {
                        Text("Férfi hang").tag(SpeakerGender.male.rawValue)
                        Text("Női hang").tag(SpeakerGender.female.rawValue)
                    }
                    Toggle("Hangmagasság figyelése (férfi / nő)", isOn: $usePitch)
                    VStack(alignment: .leading) {
                        Text("Beszéd sebessége")
                        Slider(value: $speechRate, in: 0.35...0.65)
                    }
                    HStack {
                        Button("♀ Női hang") { testVoice(.female) }
                            .buttonStyle(.bordered)
                        Spacer()
                        Button("♂ Férfi hang") { testVoice(.male) }
                            .buttonStyle(.bordered)
                    }
                    if !voiceTestResult.isEmpty {
                        Text(verbatim: voiceTestResult).font(.callout)
                    }
                }
            } header: {
                Text("Felolvasás")
            } footer: {
                if speechEngine == SpeechEngine.elevenlabs.rawValue {
                    Text("Kulcs: elevenlabs.io → Developers → API Keys. A hang-azonosítót a Voices oldalon találod (a hang menüjében: Copy voice ID). Alapból: Vivianna (női) és Gábor (férfi). A könyvtárból választott hangot előbb add hozzá a saját hangjaidhoz.")
                } else {
                    Text("Szebb hanghoz: iPhone Beállítások → Kisegítő lehetőségek → Felolvasott tartalom → Hangok → Magyar → töltsd le a „Fejlett” hangot. Ha nincs magyar férfihang, mélyebb hangon olvassa a férfiak sorait.")
                }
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
        }
        .navigationTitle("Magyar feliratfordítás")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func runTest() {
        testResult = "Fordítás…"
        SubtitleTranslator.testTranslate("LUCIA: We need to get out of here before they find us.") { result in
            DispatchQueue.main.async { testResult = result }
        }
    }

    private func testVoice(_ gender: SpeakerGender) {
        let text = gender == .female
            ? "Szia! Én olvasom fel a női szereplők mondatait."
            : "Szia! Én olvasom fel a férfi szereplők mondatait."
        if speechEngine == SpeechEngine.elevenlabs.rawValue {
            let key = elevenKey.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { voiceTestResult = "❌ Előbb írd be az ElevenLabs API-kulcsot."; return }
            var voice = (gender == .female ? femaleVoice : maleVoice).trimmingCharacters(in: .whitespacesAndNewlines)
            if voice.isEmpty { voice = gender == .female ? SubtitleKeys.defaultFemaleVoice : SubtitleKeys.defaultMaleVoice }
            var model = elevenModel.trimmingCharacters(in: .whitespacesAndNewlines)
            if model.isEmpty { model = SubtitleKeys.defaultElevenModel }
            voiceTestResult = "Hang készül…"
            SubtitleTranslator.fetchElevenLabs(text, voice: voice, model: model, key: key, rate: speechRate) { result in
                DispatchQueue.main.async {
                    switch result {
                    case .success(let data):
                        voiceTestResult = "✅ Működik"
                        testPlayer = try? AVAudioPlayer(data: data)
                        testPlayer?.play()
                    case .failure(let err):
                        voiceTestResult = "❌ \(err.localizedDescription)"
                    }
                }
            }
        } else {
            let u = AVSpeechUtterance(string: text)
            let (voice, real) = SubtitleTranslator.systemVoice(for: gender)
            u.voice = voice
            if !real { u.pitchMultiplier = gender == .male ? 0.72 : 1.15 }
            u.rate = Float(speechRate)
            testSynth.speak(u)
            voiceTestResult = real ? "" : "Nincs külön magyar \(gender == .male ? "férfi" : "női") hang a telefonon, ezért a hangmagasságot változtatom."
        }
    }
}

extension SubtitleTranslator {
    /// One-off translation used by the settings screen's test button.
    static func testTranslate(_ text: String, completion: @escaping (String) -> Void) {
        let provider = SubtitleProvider(rawValue: SubtitleKeys.string(SubtitleKeys.provider)) ?? .claude
        switch provider {
        case .deepl:
            let key = SubtitleKeys.string(SubtitleKeys.deeplKey)
            if key.isEmpty { completion("❌ Előbb írd be a DeepL API-kulcsot."); return }
            translateDeepL(text, context: "", key: key) { result in
                switch result {
                case .success(let hu): completion("✅ \(text)\n→ \(hu)")
                case .failure(let err): completion("❌ \(err.localizedDescription)")
                }
            }
        case .claude:
            let key = SubtitleKeys.string(SubtitleKeys.claudeKey)
            if key.isEmpty { completion("❌ Előbb írd be a Claude API-kulcsot."); return }
            var model = SubtitleKeys.string(SubtitleKeys.claudeModel)
            if model.isEmpty { model = SubtitleKeys.defaultClaudeModel }
            translateClaude(text, context: "", knownSpeakers: "", pitch: PitchHint(hz: 0, gender: .unknown),
                            key: key, model: model) { result in
                switch result {
                case .success(let t):
                    let who = t.gender == .female ? "♀ nő" : t.gender == .male ? "♂ férfi" : "ismeretlen"
                    completion("✅ \(text)\n→ \(t.text)\nBeszélő: \(t.speaker ?? "–") (\(who))")
                case .failure(let err): completion("❌ \(err.localizedDescription)")
                }
            }
        }
    }
}
