// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Magyar feliratfordítás: keeps the last few seconds of game audio as 16 kHz mono and estimates the
// pitch (fundamental frequency) of the voice in it with a normalised autocorrelation. Typical adult
// male speech sits around 85–165 Hz, female speech around 165–255 Hz. Game music and effects make
// this only a hint, so the translator combines it with the speaker name in the subtitle.

#import "PyluxVoicePitch.h"
#import <math.h>
#import <os/lock.h>
#import <stdlib.h>
#import <string.h>

#define TARGET_RATE 16000
#define HISTORY_SECONDS 5
#define HISTORY_LEN (TARGET_RATE * HISTORY_SECONDS)

static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;
static float g_hist[HISTORY_LEN];
static size_t g_write = 0;      // next write index
static size_t g_filled = 0;     // valid samples in history
static uint32_t g_channels = 2;
static uint32_t g_decim = 3;    // 48 kHz → 16 kHz
static float g_acc = 0;
static uint32_t g_acc_n = 0;

void pylux_voice_pitch_set_format(uint32_t channels, uint32_t rate) {
    os_unfair_lock_lock(&g_lock);
    g_channels = channels ? channels : 1;
    uint32_t d = (rate + TARGET_RATE / 2) / TARGET_RATE;
    g_decim = d ? d : 1;
    g_write = 0;
    g_filled = 0;
    g_acc = 0;
    g_acc_n = 0;
    os_unfair_lock_unlock(&g_lock);
}

void pylux_voice_pitch_push(const int16_t *buf, size_t total_interleaved_samples) {
    if (!buf || total_interleaved_samples == 0)
        return;
    os_unfair_lock_lock(&g_lock);
    const uint32_t ch = g_channels;
    const size_t frames = total_interleaved_samples / ch;
    for (size_t i = 0; i < frames; i++) {
        // Downmix: average all channels (dialogue is usually centred).
        int32_t sum = 0;
        for (uint32_t c = 0; c < ch; c++)
            sum += buf[i * ch + c];
        g_acc += (float)sum / (float)ch / 32768.0f;
        if (++g_acc_n >= g_decim) {
            g_hist[g_write] = g_acc / (float)g_acc_n;
            g_write = (g_write + 1) % HISTORY_LEN;
            if (g_filled < HISTORY_LEN)
                g_filled++;
            g_acc = 0;
            g_acc_n = 0;
        }
    }
    os_unfair_lock_unlock(&g_lock);
}

static int cmp_float(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

float pylux_voice_pitch_estimate(double seconds, float *voicedFraction) {
    if (voicedFraction)
        *voicedFraction = 0;
    size_t want = (size_t)(seconds * TARGET_RATE);
    if (want > HISTORY_LEN)
        want = HISTORY_LEN;

    float *x = malloc(want * sizeof(float));
    if (!x)
        return 0;

    os_unfair_lock_lock(&g_lock);
    if (g_filled < TARGET_RATE / 2) { // need at least 0.5 s
        os_unfair_lock_unlock(&g_lock);
        free(x);
        return 0;
    }
    if (want > g_filled)
        want = g_filled;
    size_t start = (g_write + HISTORY_LEN - want) % HISTORY_LEN;
    for (size_t i = 0; i < want; i++)
        x[i] = g_hist[(start + i) % HISTORY_LEN];
    os_unfair_lock_unlock(&g_lock);

    // Simple pre-emphasis-free band limit: remove DC per frame below.
    const size_t frame = 640;                   // 40 ms
    const size_t hop = 320;                     // 20 ms
    const size_t min_lag = TARGET_RATE / 400;   // 400 Hz
    const size_t max_lag = TARGET_RATE / 70;    // 70 Hz
    size_t n_frames = want > frame + max_lag ? (want - frame - max_lag) / hop + 1 : 0;
    if (n_frames == 0) {
        free(x);
        return 0;
    }

    float *pitches = malloc(n_frames * sizeof(float));
    size_t n_voiced = 0;
    float buf[640 + 230];

    for (size_t f = 0; f < n_frames; f++) {
        const float *s = x + f * hop;
        size_t len = frame + max_lag;
        // DC removal + energy
        float mean = 0;
        for (size_t i = 0; i < len; i++)
            mean += s[i];
        mean /= (float)len;
        float energy = 0;
        for (size_t i = 0; i < len; i++) {
            buf[i] = s[i] - mean;
            if (i < frame)
                energy += buf[i] * buf[i];
        }
        float rms = sqrtf(energy / (float)frame);
        if (rms < 0.01f) // silence
            continue;

        float rr[240];
        float best = 0;
        size_t best_lag = 0;
        for (size_t lag = min_lag; lag <= max_lag; lag++) {
            float num = 0, e1 = 0, e2 = 0;
            for (size_t i = 0; i < frame; i++) {
                float a = buf[i], b = buf[i + lag];
                num += a * b;
                e1 += a * a;
                e2 += b * b;
            }
            float r = num / (sqrtf(e1 * e2) + 1e-9f);
            rr[lag] = r;
            if (r > best) {
                best = r;
                best_lag = lag;
            }
        }
        // Prefer the shortest lag that is a local peak close to the best one (avoids octave errors,
        // which would make a female voice look like a male one).
        for (size_t lag = min_lag + 1; lag < best_lag; lag++) {
            if (rr[lag] > best * 0.9f && rr[lag] >= rr[lag - 1] && rr[lag] >= rr[lag + 1]) {
                best_lag = lag;
                break;
            }
        }
        if (best >= 0.55f && best_lag)
            pitches[n_voiced++] = (float)TARGET_RATE / (float)best_lag;
    }

    float result = 0;
    if (n_voiced >= 5) {
        qsort(pitches, n_voiced, sizeof(float), cmp_float);
        result = pitches[n_voiced / 2];
    }
    if (voicedFraction)
        *voicedFraction = (float)n_voiced / (float)n_frames;
    free(pitches);
    free(x);
    return result;
}
