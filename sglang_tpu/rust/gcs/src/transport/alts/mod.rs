//! Asynchronous TCP stream that sends and receives authenticated ALTS records.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::{Buf, BytesMut};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::TcpStream;

mod handshake;
pub use handshake::connect_alts_stream;

mod record;
#[cfg(test)]
mod tests;
use record::{AltsRekeyCrypter, ALTS_FRAME_OVERHEAD, ALTS_REKEY_KEY_DATA_LEN};

// The outbound limit includes the header and authentication tag.
const MAX_OUTBOUND_FRAME_BYTES: usize = 256 * 1024;
const READ_AHEAD_BYTES: usize = 128 * 1024;

pub struct AltsStream {
    inner: TcpStream,
    tx_crypter: AltsRekeyCrypter,
    rx_crypter: AltsRekeyCrypter,
    max_plain_chunk: usize,
    tx_wire_buf: BytesMut,
    rx_wire_buf: BytesMut,
    rx_plain_buf: BytesMut,
}

impl AltsStream {
    pub fn new(
        inner: TcpStream,
        key_data: &[u8; ALTS_REKEY_KEY_DATA_LEN],
        max_plain_chunk: usize,
    ) -> Self {
        Self {
            inner,
            tx_crypter: AltsRekeyCrypter::new(key_data, true),
            rx_crypter: AltsRekeyCrypter::new(key_data, false),
            // Reserve one outbound frame per buffer, including headers and tag.
            max_plain_chunk: max_plain_chunk
                .clamp(1, MAX_OUTBOUND_FRAME_BYTES - ALTS_FRAME_OVERHEAD),
            tx_wire_buf: BytesMut::with_capacity(MAX_OUTBOUND_FRAME_BYTES),
            rx_wire_buf: BytesMut::with_capacity(MAX_OUTBOUND_FRAME_BYTES),
            rx_plain_buf: BytesMut::new(),
        }
    }
}

impl AsyncRead for AltsStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = &mut *self;
        loop {
            if !this.rx_plain_buf.is_empty() {
                let to_copy = this.rx_plain_buf.len().min(buf.remaining());
                buf.put_slice(&this.rx_plain_buf.split_to(to_copy));
                if this.rx_plain_buf.is_empty() {
                    this.rx_plain_buf = BytesMut::new();
                }
                return Poll::Ready(Ok(()));
            }

            match this
                .rx_crypter
                .try_decrypt_next_frame(&mut this.rx_wire_buf, &mut this.rx_plain_buf)
            {
                Ok(true) => continue,
                Ok(false) => {}
                Err(e) => return Poll::Ready(Err(e)),
            }

            this.rx_wire_buf.reserve(READ_AHEAD_BYTES);
            let filled_len = {
                let spare = this.rx_wire_buf.spare_capacity_mut();
                let mut rbuf = ReadBuf::uninit(spare);
                match Pin::new(&mut this.inner).poll_read(cx, &mut rbuf) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                    Poll::Ready(Ok(())) => rbuf.filled().len(),
                }
            };
            if filled_len == 0 {
                if this.rx_wire_buf.is_empty() {
                    return Poll::Ready(Ok(()));
                } else {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "EOF mid-ALTS frame",
                    )));
                }
            }
            // SAFETY: `filled_len` bytes of the spare capacity were initialized by the inner
            // `poll_read` through `rbuf`, and the capacity was reserved above.
            // SAFETY: ReadBuf reports only initialized bytes in the reserved spare capacity.
            unsafe {
                let new_len = this.rx_wire_buf.len() + filled_len;
                this.rx_wire_buf.set_len(new_len);
            }
        }
    }
}

impl AltsStream {
    /// Writes buffered ciphertext to the socket until it is empty or the socket is full.
    fn poll_drain(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        while !self.tx_wire_buf.is_empty() {
            match std::task::ready!(Pin::new(&mut self.inner).poll_write(cx, &self.tx_wire_buf))? {
                0 => {
                    return Poll::Ready(Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "ALTS TCP write zero",
                    )));
                }
                n => self.tx_wire_buf.advance(n),
            }
        }
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for AltsStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = &mut *self;
        std::task::ready!(this.poll_drain(cx))?;

        if buf.is_empty() {
            return Poll::Ready(Ok(0));
        }

        let take = buf.len().min(this.max_plain_chunk);
        this.tx_crypter
            .encrypt_record(&buf[..take], &mut this.tx_wire_buf)?;

        // Ciphertext that does not fit stays buffered for the next write or flush.
        if let Poll::Ready(Err(e)) = this.poll_drain(cx) {
            return Poll::Ready(Err(e));
        }

        Poll::Ready(Ok(take))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = &mut *self;
        std::task::ready!(this.poll_drain(cx))?;
        Pin::new(&mut this.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.as_mut().poll_flush(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
            Poll::Ready(Ok(())) => {}
        }
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}
