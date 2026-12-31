//! Reading a recording from a RIFF WAVE file (bead `frankensim-rwpsv`).
//!
//! [`read_wav`] takes the bytes of a file and returns its samples as numbers between -1 and 1,
//! one list per channel, with the sample rate. It reads integer PCM of 8, 16, 24 and 32 bits,
//! IEEE floats of 32 and 64 bits, and the same in `WAVE_FORMAT_EXTENSIBLE` form, with any
//! number of channels. Compressed encodings are refused by their format tag. A file cut short,
//! a data chunk that is not a whole number of frames, or a header that does not agree with
//! itself is refused rather than read in part.
//!
//! A WAVE file holds no sound level: its samples are fractions of the recorder's full scale.
//! The metrics of this crate that need pascals take the samples multiplied by a stated full
//! scale, or scaled to a stated level.

use core::fmt;

/// The largest file read, 64 MiB: about six minutes of 48 kHz 16-bit stereo.
pub const MAX_WAV_BYTES: usize = 64 * 1024 * 1024;

/// The integer PCM format tag.
const PCM: u16 = 1;
/// The IEEE float format tag.
const FLOAT: u16 = 3;
/// The extensible format tag, whose subformat names PCM or float.
const EXTENSIBLE: u16 = 0xFFFE;

/// A recording, as fractions of full scale.
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    /// Samples per second of each channel, Hz.
    pub sample_rate: u32,
    /// Bits per sample as stored.
    pub bits_per_sample: u16,
    /// Whether the samples are stored as floats.
    pub float: bool,
    /// One list of samples per channel, each between -1 and 1 for integer data.
    pub channels: Vec<Vec<f64>>,
}

impl Recording {
    /// Samples in each channel.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Length of the recording, s.
    #[must_use]
    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate)
    }
}

/// Why a file was not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WavError {
    /// The bytes are not a RIFF WAVE file, or its chunks do not agree with each other.
    Format(&'static str),
    /// An encoding this reader does not decode.
    Unsupported {
        /// The format tag (after resolving the extensible subformat).
        format_tag: u16,
        /// Bits per sample.
        bits_per_sample: u16,
    },
    /// The file is larger than [`MAX_WAV_BYTES`].
    TooLarge {
        /// Its size in bytes.
        bytes: usize,
    },
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WavError::Format(what) => write!(f, "not a readable WAVE file: {what}"),
            WavError::Unsupported {
                format_tag,
                bits_per_sample,
            } => write!(
                f,
                "WAVE format tag {format_tag} with {bits_per_sample} bits per sample is not \
                 read; integer PCM of 8, 16, 24 or 32 bits and floats of 32 or 64 bits are"
            ),
            WavError::TooLarge { bytes } => write!(
                f,
                "the file has {bytes} bytes, more than the {} MiB read",
                MAX_WAV_BYTES / (1024 * 1024)
            ),
        }
    }
}

impl std::error::Error for WavError {}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// The format chunk's fields that decoding needs.
struct Format {
    tag: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits: u16,
}

fn format(chunk: &[u8]) -> Result<Format, WavError> {
    if chunk.len() < 16 {
        return Err(WavError::Format("the fmt chunk is shorter than 16 bytes"));
    }
    let mut tag = u16_at(chunk, 0);
    if tag == EXTENSIBLE {
        // cbSize (2), valid bits (2), channel mask (4), then the subformat GUID, whose first
        // two bytes are the plain format tag.
        if chunk.len() < 40 || u16_at(chunk, 16) < 22 {
            return Err(WavError::Format(
                "the extensible fmt chunk is shorter than 40 bytes",
            ));
        }
        tag = u16_at(chunk, 24);
    }
    let format = Format {
        tag,
        channels: u16_at(chunk, 2),
        sample_rate: u32_at(chunk, 4),
        block_align: u16_at(chunk, 12),
        bits: u16_at(chunk, 14),
    };
    if format.channels == 0 {
        return Err(WavError::Format("the fmt chunk gives no channels"));
    }
    if format.sample_rate == 0 {
        return Err(WavError::Format(
            "the fmt chunk gives a sample rate of zero",
        ));
    }
    let width = match (format.tag, format.bits) {
        (PCM, 8 | 16 | 24 | 32) | (FLOAT, 32 | 64) => usize::from(format.bits / 8),
        (tag, bits) => {
            return Err(WavError::Unsupported {
                format_tag: tag,
                bits_per_sample: bits,
            });
        }
    };
    if usize::from(format.block_align) != width * usize::from(format.channels) {
        return Err(WavError::Format(
            "the block alignment is not the channel count times the sample width",
        ));
    }
    Ok(format)
}

/// One sample as a fraction of full scale.
fn sample(format: &Format, bytes: &[u8]) -> f64 {
    match (format.tag, format.bits) {
        (PCM, 8) => (f64::from(bytes[0]) - 128.0) / 128.0,
        (PCM, 16) => f64::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0,
        (PCM, 24) => {
            let value = i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8;
            f64::from(value) / 8_388_608.0
        }
        (PCM, _) => {
            f64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                / 2_147_483_648.0
        }
        (_, 32) => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        _ => f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
    }
}

/// Read a RIFF WAVE file.
///
/// Chunks other than `fmt ` and `data` are skipped, with RIFF's padding to an even length. The
/// RIFF size field is not trusted; the chunks themselves must fit in the file.
///
/// # Errors
/// [`WavError::TooLarge`] past [`MAX_WAV_BYTES`]; [`WavError::Unsupported`] for an encoding
/// not listed in the module documentation; [`WavError::Format`] for anything else that does
/// not read, including a float sample that is not finite.
pub fn read_wav(bytes: &[u8]) -> Result<Recording, WavError> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err(WavError::TooLarge { bytes: bytes.len() });
    }
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::Format(
            "it does not begin with a RIFF WAVE header",
        ));
    }
    let mut at = 12;
    let mut found: Option<Format> = None;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let length = u32_at(bytes, at + 4) as usize;
        let start = at + 8;
        let Some(end) = start.checked_add(length).filter(|end| *end <= bytes.len()) else {
            return Err(WavError::Format("a chunk runs past the end of the file"));
        };
        match id {
            b"fmt " if found.is_some() => {
                return Err(WavError::Format("it has two fmt chunks"));
            }
            b"fmt " => found = Some(format(&bytes[start..end])?),
            b"data" if data.is_some() => {
                return Err(WavError::Format("it has two data chunks"));
            }
            b"data" => data = Some(&bytes[start..end]),
            _ => {}
        }
        at = end + (length & 1);
    }
    let format = found.ok_or(WavError::Format("it has no fmt chunk"))?;
    let data = data.ok_or(WavError::Format("it has no data chunk"))?;
    let frame = usize::from(format.block_align);
    if data.is_empty() || data.len() % frame != 0 {
        return Err(WavError::Format(
            "its data chunk is empty or not a whole number of frames",
        ));
    }
    let width = usize::from(format.bits / 8);
    let count = usize::from(format.channels);
    let mut channels: Vec<Vec<f64>> = (0..count)
        .map(|_| Vec::with_capacity(data.len() / frame))
        .collect();
    for frame_bytes in data.chunks_exact(frame) {
        for (channel, bytes) in channels.iter_mut().zip(frame_bytes.chunks_exact(width)) {
            channel.push(sample(&format, bytes));
        }
    }
    if format.tag == FLOAT && channels.iter().flatten().any(|value| !value.is_finite()) {
        return Err(WavError::Format("a float sample is not a finite number"));
    }
    Ok(Recording {
        sample_rate: format.sample_rate,
        bits_per_sample: format.bits,
        float: format.tag == FLOAT,
        channels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAVE file with an optional chunk before the data, written field by field.
    fn wave(tag: u16, channels: u16, bits: u16, extensible: bool, payload: &[u8]) -> Vec<u8> {
        let align = channels * bits / 8;
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&(if extensible { EXTENSIBLE } else { tag }).to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&48_000u32.to_le_bytes());
        fmt.extend_from_slice(&(48_000 * u32::from(align)).to_le_bytes());
        fmt.extend_from_slice(&align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        if extensible {
            fmt.extend_from_slice(&22u16.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&0u32.to_le_bytes());
            fmt.extend_from_slice(&tag.to_le_bytes());
            fmt.extend_from_slice(&[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
        }
        let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
        for (id, body) in [
            (b"fmt ", fmt.as_slice()),
            (b"LIST", b"odd".as_slice()),
            (b"data", payload),
        ] {
            out.extend_from_slice(id);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            if body.len() % 2 == 1 {
                out.push(0);
            }
        }
        let size = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&size.to_le_bytes());
        out
    }

    /// Each encoding decodes to the fractions of full scale it was written from, channel by
    /// channel, after an odd-length chunk that must be skipped with its padding byte.
    #[test]
    fn every_listed_encoding_reads_back() {
        let pcm16: Vec<u8> = [16384i16, -32768, 32767, -8192]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let read = read_wav(&wave(PCM, 2, 16, false, &pcm16)).expect("pcm16");
        assert_eq!(
            read.channels,
            vec![vec![0.5, 32767.0 / 32768.0], vec![-1.0, -0.25]]
        );
        assert_eq!(
            (read.sample_rate, read.frames(), read.float),
            (48_000, 2, false)
        );

        let pcm24 = [0x00, 0x00, 0x40, 0x00, 0x00, 0xC0, 0xFF, 0xFF, 0xFF];
        let read = read_wav(&wave(PCM, 1, 24, true, &pcm24)).expect("pcm24 extensible");
        assert_eq!(read.channels, vec![vec![0.5, -0.5, -1.0 / 8_388_608.0]]);

        let pcm8 = [128u8, 255, 0, 192];
        let read = read_wav(&wave(PCM, 1, 8, false, &pcm8)).expect("pcm8");
        assert_eq!(read.channels, vec![vec![0.0, 127.0 / 128.0, -1.0, 0.5]]);

        let pcm32: Vec<u8> = [i32::MIN, 1 << 30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let read = read_wav(&wave(PCM, 1, 32, false, &pcm32)).expect("pcm32");
        assert_eq!(read.channels, vec![vec![-1.0, 0.5]]);

        let f32s: Vec<u8> = [0.25f32, -0.75]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let read = read_wav(&wave(FLOAT, 1, 32, true, &f32s)).expect("float32 extensible");
        assert_eq!(
            (read.channels.clone(), read.float),
            (vec![vec![0.25, -0.75]], true)
        );

        let f64s: Vec<u8> = [0.1f64, 1.5].iter().flat_map(|v| v.to_le_bytes()).collect();
        let read = read_wav(&wave(FLOAT, 1, 64, false, &f64s)).expect("float64");
        assert_eq!(read.channels, vec![vec![0.1, 1.5]]);
        assert!((read.seconds() - 2.0 / 48_000.0).abs() < 1e-18);
    }

    /// What cannot be read whole is refused, and says why.
    #[test]
    fn files_that_do_not_read_whole_are_refused() {
        let good = wave(PCM, 1, 16, false, &[0, 0, 1, 0]);
        let mut cut = good.clone();
        cut.truncate(good.len() - 1);
        let mut wrong_align = good.clone();
        wrong_align[32] = 4;
        let nan: Vec<u8> = f32::NAN.to_le_bytes().to_vec();
        for (bytes, expected) in [
            (
                b"RIFX\0\0\0\0WAVE".to_vec(),
                WavError::Format("it does not begin with a RIFF WAVE header"),
            ),
            (
                cut,
                WavError::Format("a chunk runs past the end of the file"),
            ),
            (
                wrong_align,
                WavError::Format(
                    "the block alignment is not the channel count times the sample width",
                ),
            ),
            (
                wave(PCM, 1, 16, false, &[0, 0, 1]),
                WavError::Format("its data chunk is empty or not a whole number of frames"),
            ),
            (
                wave(2, 1, 4, false, &[0, 0]),
                WavError::Unsupported {
                    format_tag: 2,
                    bits_per_sample: 4,
                },
            ),
            (
                wave(FLOAT, 1, 16, false, &[0, 0]),
                WavError::Unsupported {
                    format_tag: 3,
                    bits_per_sample: 16,
                },
            ),
            (
                wave(FLOAT, 1, 32, false, &nan),
                WavError::Format("a float sample is not a finite number"),
            ),
            (
                b"RIFF\x04\0\0\0WAVE".to_vec(),
                WavError::Format("it has no fmt chunk"),
            ),
        ] {
            assert_eq!(read_wav(&bytes), Err(expected));
        }
        let message = read_wav(&wave(2, 1, 4, false, &[0, 0]))
            .unwrap_err()
            .to_string();
        assert!(message.contains("format tag 2 with 4 bits"), "{message}");
    }
}
