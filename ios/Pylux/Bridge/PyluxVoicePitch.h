// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// Magyar feliratfordítás: rough speaker pitch estimate from the game audio (male / female voice hint).

#ifndef PyluxVoicePitch_h
#define PyluxVoicePitch_h

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Called by the audio output when the stream format is known.
void pylux_voice_pitch_set_format(uint32_t channels, uint32_t rate);

/// Called with every decoded interleaved int16 audio frame (audio thread). Cheap.
void pylux_voice_pitch_push(const int16_t *buf, size_t total_interleaved_samples);

/// Median fundamental frequency (Hz) of the voiced parts of the last `seconds` of game audio,
/// or 0 if there was not enough voiced sound. `voicedFraction` (optional) receives 0…1.
float pylux_voice_pitch_estimate(double seconds, float *voicedFraction);

#ifdef __cplusplus
}
#endif

#endif
