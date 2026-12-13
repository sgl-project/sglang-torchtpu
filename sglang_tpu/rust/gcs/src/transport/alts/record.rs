//! ALTS frame encoding, authentication and record counters.

use bytes::{Buf, BytesMut};
use hmac::{Hmac, Mac};
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_128_GCM};
use sha2::Sha256;
use std::io;

type HmacSha256 = Hmac<Sha256>;

// Bound buffering before the entire frame is available for authentication.
const MAX_INBOUND_BODY_BYTES: usize = 16 * 1024 * 1024;

// ALTS record protocol framing: a 4-byte length plus a 4-byte message type, then the sealed body
// with a 16-byte AES-GCM tag; message type 6 is the record protocol's data frame.
const ALTS_FRAME_HEADER_LEN: usize = 8;
const ALTS_FRAME_TAG_LEN: usize = 16;
pub const ALTS_FRAME_OVERHEAD: usize = ALTS_FRAME_HEADER_LEN + ALTS_FRAME_TAG_LEN;
const ALTS_FRAME_MESSAGE_TYPE: u32 = 0x0000_0006;
// Key material of ALTSRP_GCM_AES128_REKEY: a 32-byte KDF key plus a 12-byte nonce mask.
pub const ALTS_REKEY_KEY_DATA_LEN: usize = 44;

pub struct AltsRekeyCrypter {
    kdf_key: [u8; 32],
    nonce_mask: [u8; 12],
    ctr: [u8; 12],
    cached_kdf_counter: [u8; 6],
    cipher: LessSafeKey,
}

/// The AES-128-GCM key for one rekey counter: the first 16 bytes of HMAC-SHA256(kdf_key, counter || 1).
fn derive_subkey(kdf_key: &[u8; 32], counter: &[u8; 6]) -> LessSafeKey {
    let mut input = [0u8; 7];
    input[0..6].copy_from_slice(counter);
    input[6] = 0x01;
    let mut mac = <HmacSha256 as Mac>::new_from_slice(kdf_key).unwrap();
    mac.update(&input);
    let digest = mac.finalize().into_bytes();
    LessSafeKey::new(UnboundKey::new(&AES_128_GCM, &digest[..16]).unwrap())
}

impl AltsRekeyCrypter {
    pub fn new(key_data: &[u8; ALTS_REKEY_KEY_DATA_LEN], is_client_tx: bool) -> Self {
        let mut kdf_key = [0u8; 32];
        let mut nonce_mask = [0u8; 12];
        kdf_key.copy_from_slice(&key_data[0..32]);
        nonce_mask.copy_from_slice(&key_data[32..44]);
        let mut ctr = [0u8; 12];
        if !is_client_tx {
            ctr[11] = 0x80;
        }
        let cached_kdf_counter: [u8; 6] = ctr[2..8].try_into().unwrap();
        Self {
            cipher: derive_subkey(&kdf_key, &cached_kdf_counter),
            kdf_key,
            nonce_mask,
            ctr,
            cached_kdf_counter,
        }
    }

    #[inline]
    fn ensure_subkey(&mut self) {
        if self.cached_kdf_counter != self.ctr[2..8] {
            self.cached_kdf_counter.copy_from_slice(&self.ctr[2..8]);
            self.cipher = derive_subkey(&self.kdf_key, &self.cached_kdf_counter);
        }
    }

    #[inline]
    fn masked_nonce(&self) -> [u8; 12] {
        std::array::from_fn(|i| self.ctr[i] ^ self.nonce_mask[i])
    }

    #[inline]
    fn increment_counter(&mut self) -> io::Result<()> {
        for i in 0..11 {
            let (next, wrapped) = self.ctr[i].overflowing_add(1);
            self.ctr[i] = next;
            if !wrapped {
                return Ok(());
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ALTS 88-bit record counter overflowed",
        ))
    }

    pub fn encrypt_record(&mut self, plain: &[u8], out: &mut BytesMut) -> io::Result<()> {
        self.ensure_subkey();
        let nonce = Nonce::assume_unique_for_key(self.masked_nonce());

        let body_len = (4 + plain.len() + ALTS_FRAME_TAG_LEN) as u32;
        let start = out.len();
        out.resize(
            start + ALTS_FRAME_HEADER_LEN + plain.len() + ALTS_FRAME_TAG_LEN,
            0,
        );
        out[start..start + 4].copy_from_slice(&body_len.to_le_bytes());
        out[start + 4..start + 8].copy_from_slice(&ALTS_FRAME_MESSAGE_TYPE.to_le_bytes());

        let payload_start = start + ALTS_FRAME_HEADER_LEN;
        let payload_end = payload_start + plain.len();
        out[payload_start..payload_end].copy_from_slice(plain);

        let tag = self
            .cipher
            .seal_in_place_separate_tag(nonce, Aad::empty(), &mut out[payload_start..payload_end])
            .map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "ALTS AES-GCM encrypt failed")
            })?;
        out[payload_end..payload_end + ALTS_FRAME_TAG_LEN].copy_from_slice(tag.as_ref());

        self.increment_counter()?;
        Ok(())
    }

    pub fn try_decrypt_next_frame(
        &mut self,
        rx_wire: &mut BytesMut,
        rx_plain: &mut BytesMut,
    ) -> io::Result<bool> {
        if rx_wire.len() < ALTS_FRAME_HEADER_LEN {
            return Ok(false);
        }
        let body_len =
            u32::from_le_bytes([rx_wire[0], rx_wire[1], rx_wire[2], rx_wire[3]]) as usize;
        let msg_type = u32::from_le_bytes([rx_wire[4], rx_wire[5], rx_wire[6], rx_wire[7]]);
        if msg_type != ALTS_FRAME_MESSAGE_TYPE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid ALTS frame message_type {msg_type:#x}"),
            ));
        }
        if !(4 + ALTS_FRAME_TAG_LEN..=MAX_INBOUND_BODY_BYTES).contains(&body_len) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid ALTS frame body_len {body_len}"),
            ));
        }
        let total_len = 4 + body_len;
        if rx_wire.len() < total_len {
            return Ok(false);
        }

        let plain_len = total_len - ALTS_FRAME_OVERHEAD;
        let mut frame = rx_wire.split_to(total_len);

        self.ensure_subkey();
        let nonce = Nonce::assume_unique_for_key(self.masked_nonce());

        self.cipher
            .open_in_place(nonce, Aad::empty(), &mut frame[ALTS_FRAME_HEADER_LEN..])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ALTS AES-GCM tag mismatch"))?;

        self.increment_counter()?;
        if rx_plain.is_empty() {
            // split_to owns this disjoint frame; retain its authenticated payload.
            frame.advance(ALTS_FRAME_HEADER_LEN);
            frame.truncate(plain_len);
            *rx_plain = frame;
        } else {
            rx_plain.extend_from_slice(
                &frame[ALTS_FRAME_HEADER_LEN..ALTS_FRAME_HEADER_LEN + plain_len],
            );
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decrypt_partial_and_multiple_frames_preserves_boundaries() {
        let key = [9; ALTS_REKEY_KEY_DATA_LEN];
        let mut tx = AltsRekeyCrypter::new(&key, false);
        let mut rx = AltsRekeyCrypter::new(&key, false);
        let mut encoded = BytesMut::new();
        tx.encrypt_record(b"alpha", &mut encoded).unwrap();
        let first_len = encoded.len();
        tx.encrypt_record(b"bravo-charlie", &mut encoded).unwrap();
        let mut wire = BytesMut::with_capacity(encoded.len());
        let mut plain = BytesMut::new();
        wire.extend_from_slice(&encoded[..ALTS_FRAME_HEADER_LEN - 1]);
        assert!(!rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        wire.extend_from_slice(&encoded[ALTS_FRAME_HEADER_LEN - 1..first_len - 1]);
        assert!(!rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(wire.len(), first_len - 1);
        assert!(plain.is_empty());
        wire.extend_from_slice(&encoded[first_len - 1..]);
        assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(&plain.split_to(2)[..], b"al");
        assert_eq!(&plain[..], b"pha");
        assert_eq!(wire.len(), encoded.len() - first_len);
        plain.advance(3);
        assert!(plain.is_empty());
        let second_address = wire.as_ptr().wrapping_add(ALTS_FRAME_HEADER_LEN);
        assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
        assert_eq!(&plain[..], b"bravo-charlie");
        assert_eq!(plain.as_ptr(), second_address);
        assert!(wire.is_empty());
    }

    #[test]
    fn alts_wire_vectors_cross_rekey_boundary_in_both_directions() {
        // Independent AES-GCM vectors for key_data = 0..43 and plaintext "kv".
        let key = std::array::from_fn(|i| i as u8);
        for (client_tx, records) in [
            (
                true,
                [
                    [
                        0x89, 0xc7, 0xa3, 0x5c, 0xbd, 0x32, 0x08, 0x95, 0xac, 0x8f, 0x6c, 0xf8,
                        0x25, 0x3a, 0xda, 0x75, 0xfd, 0x51,
                    ],
                    [
                        0xd6, 0x98, 0x44, 0xa8, 0xff, 0xb0, 0xae, 0x4f, 0xdf, 0x4f, 0x81, 0xba,
                        0xe9, 0x39, 0x4c, 0x61, 0x20, 0x64,
                    ],
                ],
            ),
            (
                false,
                [
                    [
                        0x42, 0xe1, 0x31, 0x1b, 0x09, 0x17, 0x7c, 0x7a, 0xe6, 0x85, 0x5c, 0xe4,
                        0xa1, 0x2d, 0x37, 0xb8, 0x38, 0x61,
                    ],
                    [
                        0x04, 0x26, 0xb9, 0x2f, 0x0a, 0x61, 0x77, 0x9f, 0xfc, 0xa5, 0xcd, 0xb7,
                        0x8d, 0x3f, 0x10, 0x9a, 0x7b, 0x86,
                    ],
                ],
            ),
        ] {
            let mut tx = AltsRekeyCrypter::new(&key, client_tx);
            let mut rx = AltsRekeyCrypter::new(&key, client_tx);
            tx.ctr[..2].fill(0xff);
            rx.ctr[..2].fill(0xff);
            for expected in records {
                let mut wire = BytesMut::new();
                tx.encrypt_record(b"kv", &mut wire).unwrap();
                assert_eq!(&wire[..8], &[22, 0, 0, 0, 6, 0, 0, 0]);
                assert_eq!(&wire[8..], &expected);
                let mut plain = BytesMut::new();
                assert!(rx.try_decrypt_next_frame(&mut wire, &mut plain).unwrap());
                assert_eq!(&plain[..], b"kv");
            }
        }
    }

    #[test]
    fn decrypt_authentication_failure_publishes_no_plaintext() {
        let key = [13; ALTS_REKEY_KEY_DATA_LEN];
        for nonempty in [false, true] {
            for corrupt_payload in [false, true] {
                let mut tx = AltsRekeyCrypter::new(&key, false);
                let mut rx = AltsRekeyCrypter::new(&key, false);
                let mut valid = BytesMut::new();
                tx.encrypt_record(b"authenticated", &mut valid).unwrap();
                let mut wire = BytesMut::from(&valid[..]);
                let byte = if corrupt_payload {
                    ALTS_FRAME_HEADER_LEN
                } else {
                    wire.len() - 1
                };
                wire[byte] ^= 1;
                let initial: &[u8] = if nonempty { b"already-published" } else { b"" };
                let mut plain = BytesMut::from(initial);
                let error = rx
                    .try_decrypt_next_frame(&mut wire, &mut plain)
                    .unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                assert_eq!(&plain[..], initial);
                // A rejected frame must not advance the record nonce.
                assert!(rx.try_decrypt_next_frame(&mut valid, &mut plain).unwrap());
                if nonempty {
                    assert_eq!(&plain[..], b"already-publishedauthenticated");
                } else {
                    assert_eq!(&plain[..], b"authenticated");
                }
            }
        }
    }
}
