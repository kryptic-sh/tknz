//! GPT-2 byte-level Unicode bijection (`bytes_to_unicode`).
//!
//! Maps every byte value `0x00..=0xFF` bijectively to a printable Unicode scalar value so
//! byte-level BPE vocabularies can represent arbitrary raw UTF-8 (and non-UTF-8) byte sequences
//! without control characters or whitespace ambiguity.

use crate::Error;
use crate::Result;

/// Upper bound (exclusive) of Unicode code points in the GPT-2 byte-level alphabet.
///
/// The 68 shifted bytes (`0x00..=0x20`, `0x7F..=0xA0`, `0xAD`) occupy `U+0100..=U+0143`,
/// so every mapped character has code point `< 0x0144` (`324`).
const MAX_MAPPED_CODE_POINT: usize = 0x0144;

const fn is_direct_byte(byte: u8) -> bool {
    matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF)
}

const fn build_byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next_cp: u32 = 0x0100;
    let mut b: usize = 0;
    while b < 256 {
        let byte = b as u8;
        if is_direct_byte(byte) {
            table[b] = byte as char;
        } else {
            // SAFETY-free: next_cp stays within 0x0100..=0x0143, all valid Unicode scalars.
            match char::from_u32(next_cp) {
                Some(ch) => table[b] = ch,
                None => panic!("GPT-2 shifted code point must be a valid Unicode scalar"),
            }
            next_cp += 1;
        }
        b += 1;
    }
    table
}

const fn build_char_to_byte_table(forward: &[char; 256]) -> [Option<u8>; MAX_MAPPED_CODE_POINT] {
    let mut table = [None; MAX_MAPPED_CODE_POINT];
    let mut b: usize = 0;
    while b < 256 {
        let cp = forward[b] as usize;
        table[cp] = Some(b as u8);
        b += 1;
    }
    table
}

/// Forward lookup table mapping each raw byte `0..=255` to its GPT-2 Unicode character.
const BYTE_TO_CHAR: [char; 256] = build_byte_to_char_table();

/// Inverse lookup table mapping GPT-2 Unicode code points (`< 0x0144`) back to raw bytes.
const CHAR_TO_BYTE: [Option<u8>; MAX_MAPPED_CODE_POINT] = build_char_to_byte_table(&BYTE_TO_CHAR);

/// Maps a single byte to its GPT-2 byte-level Unicode character in O(1) time.
#[must_use]
pub const fn byte_to_char(byte: u8) -> char {
    BYTE_TO_CHAR[byte as usize]
}

/// Maps a GPT-2 byte-level Unicode character back to its raw byte in O(1) time.
///
/// Returns `None` if `ch` is not part of the 256-character GPT-2 byte-level alphabet.
#[must_use]
pub const fn char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < MAX_MAPPED_CODE_POINT {
        CHAR_TO_BYTE[cp]
    } else {
        None
    }
}

/// Encodes a slice of raw bytes into a GPT-2 byte-level Unicode string.
#[must_use]
pub fn encode_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &byte in bytes {
        out.push(byte_to_char(byte));
    }
    out
}

/// Decodes a GPT-2 byte-level Unicode string back into its original raw bytes.
///
/// # Errors
///
/// Returns [`Error::InvalidFormat`] if `text` contains any character outside the 256-character
/// GPT-2 byte-level alphabet.
pub fn decode_bytes(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let Some(byte) = char_to_byte(ch) else {
            return Err(Error::InvalidFormat(format!(
                "character {:?} (U+{:04X}) is not in the GPT-2 byte-level alphabet",
                ch, ch as u32
            )));
        };
        out.push(byte);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn all_256_bytes_roundtrip_bijectively_through_tables() {
        let mut seen_chars = HashSet::with_capacity(256);
        for b in 0u8..=u8::MAX {
            let ch = byte_to_char(b);
            assert!(
                seen_chars.insert(ch),
                "duplicate char {ch:?} produced for byte 0x{b:02X}"
            );
            assert_eq!(char_to_byte(ch), Some(b));
        }
        assert_eq!(seen_chars.len(), 256);
    }

    #[test]
    fn known_gpt2_reference_mappings_match_openai_spec() {
        // Printable ASCII stays identical.
        assert_eq!(byte_to_char(b'!'), '!');
        assert_eq!(byte_to_char(b'A'), 'A');
        assert_eq!(byte_to_char(b'~'), '~');
        // Shifted control and whitespace bytes.
        assert_eq!(byte_to_char(0x00), '\u{0100}');
        assert_eq!(byte_to_char(b'\n'), '\u{010A}');
        assert_eq!(byte_to_char(b' '), 'Ġ'); // U+0120
        assert_eq!(byte_to_char(0x7F), '\u{0121}');
        assert_eq!(byte_to_char(0xA0), '\u{0142}');
        assert_eq!(byte_to_char(0xAD), '\u{0143}');
        // Direct Latin-1 ranges.
        assert_eq!(byte_to_char(0xA1), '¡');
        assert_eq!(byte_to_char(0xAC), '¬');
        assert_eq!(byte_to_char(0xAE), '®');
        assert_eq!(byte_to_char(0xFF), 'ÿ');
    }

    #[test]
    fn encode_and_decode_bytes_roundtrip_all_256_values_and_utf8() {
        let all_bytes: Vec<u8> = (0u8..=u8::MAX).collect();
        let encoded = encode_bytes(&all_bytes);
        let decoded = decode_bytes(&encoded).unwrap();
        assert_eq!(decoded, all_bytes);

        let text = " Hello, 世界! 🚀\n\t\r";
        let encoded_text = encode_bytes(text.as_bytes());
        assert!(encoded_text.starts_with("ĠHello"));
        assert_eq!(decode_bytes(&encoded_text).unwrap(), text.as_bytes());
    }

    #[test]
    fn unmapped_characters_return_none_and_invalid_format_error() {
        // Raw ASCII space and NUL are shifted, so they are not valid encoded chars.
        assert_eq!(char_to_byte(' '), None);
        assert_eq!(char_to_byte('\0'), None);
        assert_eq!(char_to_byte('\u{00AD}'), None);
        assert_eq!(char_to_byte('\u{0144}'), None);
        assert_eq!(char_to_byte('中'), None);

        let err = decode_bytes("Ġhello world").unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)));
        assert!(err.to_string().contains("U+0020"));
    }
}
