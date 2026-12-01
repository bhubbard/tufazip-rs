//! Background-threaded arithmetic encoder pipeline for overlapping GPU forward/backward
//! passes with CPU frequency-table construction and range coding.

use std::fs::File;
use std::io::BufWriter;
use std::sync::{mpsc, Arc, OnceLock};
use std::thread::JoinHandle;

use tufazip_arith::{make_freq_table_into, ArithmeticEncoder, BitOutputState, EncoderState};

use crate::error::CodecError;

/// Exact mid-stream snapshot of the background [`ArithmeticEncoder`] and accumulated NLL.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct EncoderSnapshot {
    /// Range coder register state (`low`, `high`, `num_underflow`).
    pub encoder_state: EncoderState,
    /// Underlying bit-output stream position and partial-byte buffer.
    pub bit_out_state: BitOutputState,
    /// Total cross-entropy in nats accumulated across all encoded tokens so far.
    pub accumulated_nats: f64,
}

type FinishResult = Result<(ArithmeticEncoder<BufWriter<File>>, f64), CodecError>;

#[cfg_attr(not(test), allow(dead_code))]
enum WorkerMsg {
    EncodeBatch {
        flat_logits: Vec<f32>,
        targets: Vec<u16>,
    },
    Snapshot(mpsc::SyncSender<Result<EncoderSnapshot, CodecError>>),
    Finish(mpsc::SyncSender<FinishResult>),
}

/// Handle to a background worker thread performing [`make_freq_table_into`] and
/// [`ArithmeticEncoder::write`] off the main compute thread.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct AsyncEncoderHandle {
    tx: Option<mpsc::SyncSender<WorkerMsg>>,
    worker: Option<JoinHandle<()>>,
    vocab_size: usize,
    latched_error: Arc<OnceLock<String>>,
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn row_cross_entropy_nats(row: &[f32], target: usize) -> f64 {
    let max_logit = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    for &v in row {
        sum_exp += f64::from(v - max_logit).exp();
    }
    let target_val = f64::from(row[target] - max_logit);
    sum_exp.ln() - target_val
}

/// Computes the exact sum of cross-entropy losses (in nats) over a flat `[batch, vocab_size]`
/// logit buffer using numerically stable `f64` log-sum-exp.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cross_entropy_sum_flat(
    flat_logits: &[f32],
    vocab_size: usize,
    targets: &[u16],
) -> f64 {
    if vocab_size == 0 || targets.is_empty() {
        return 0.0;
    }
    let mut total_nats = 0.0f64;
    for (row, &tgt) in flat_logits.chunks_exact(vocab_size).zip(targets.iter()) {
        let target_idx = usize::from(tgt);
        if target_idx < vocab_size {
            total_nats += row_cross_entropy_nats(row, target_idx);
        }
    }
    total_nats
}

#[cfg_attr(not(test), allow(dead_code))]
impl AsyncEncoderHandle {
    /// Spawns a background encoder worker fed by a bounded channel of capacity `queue_depth.max(1)`.
    pub(crate) fn spawn(
        encoder: ArithmeticEncoder<BufWriter<File>>,
        vocab_size: usize,
        queue_depth: usize,
    ) -> Self {
        let capacity = queue_depth.max(1);
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(capacity);
        let latched_error = Arc::new(OnceLock::new());
        let worker_error = Arc::clone(&latched_error);

        let worker = std::thread::spawn(move || {
            let mut encoder = Some(encoder);
            let mut freq_buf = vec![0u32; vocab_size];
            let mut accumulated_nats = 0.0f64;

            while let Ok(msg) = rx.recv() {
                match msg {
                    WorkerMsg::EncodeBatch {
                        flat_logits,
                        targets,
                    } => {
                        if worker_error.get().is_some() || vocab_size == 0 || targets.is_empty() {
                            continue;
                        }
                        let Some(enc) = encoder.as_mut() else {
                            let _ = worker_error
                                .set("async encoder received batch after finish".to_owned());
                            continue;
                        };
                        for (row, &tgt) in flat_logits.chunks_exact(vocab_size).zip(targets.iter())
                        {
                            let target_idx = usize::from(tgt);
                            make_freq_table_into(row, &mut freq_buf);
                            if let Err(err) = enc.write(&freq_buf, target_idx) {
                                let _ = worker_error.set(err.to_string());
                                break;
                            }
                            accumulated_nats += row_cross_entropy_nats(row, target_idx);
                        }
                    }
                    WorkerMsg::Snapshot(reply) => {
                        if let Some(msg) = worker_error.get() {
                            let _ = reply.send(Err(CodecError::InvalidData(msg.clone())));
                            continue;
                        }
                        let Some(enc) = encoder.as_mut() else {
                            let _ = reply.send(Err(CodecError::InvalidData(
                                "async encoder already finished".to_owned(),
                            )));
                            continue;
                        };
                        let res = match enc.bit_stream_mut().state() {
                            Ok(bit_out_state) => Ok(EncoderSnapshot {
                                encoder_state: enc.state(),
                                bit_out_state,
                                accumulated_nats,
                            }),
                            Err(err) => {
                                let _ = worker_error.set(err.to_string());
                                Err(CodecError::from(err))
                            }
                        };
                        let _ = reply.send(res);
                    }
                    WorkerMsg::Finish(reply) => {
                        if let Some(msg) = worker_error.get() {
                            let _ = reply.send(Err(CodecError::InvalidData(msg.clone())));
                            break;
                        }
                        if let Some(enc) = encoder.take() {
                            let _ = reply.send(Ok((enc, accumulated_nats)));
                        } else {
                            let _ = reply.send(Err(CodecError::InvalidData(
                                "async encoder already finished".to_owned(),
                            )));
                        }
                        break;
                    }
                }
            }
        });

        Self {
            tx: Some(tx),
            worker: Some(worker),
            vocab_size,
            latched_error,
        }
    }

    fn check_latched_error(&self) -> Result<(), CodecError> {
        if let Some(msg) = self.latched_error.get() {
            return Err(CodecError::InvalidData(msg.clone()));
        }
        Ok(())
    }

    /// Validates batch dimensions and enqueues `flat_logits` and `targets` for encoding.
    pub(crate) fn submit_batch(
        &mut self,
        flat_logits: Vec<f32>,
        targets: Vec<u16>,
    ) -> Result<(), CodecError> {
        self.check_latched_error()?;

        let expected_len = targets
            .len()
            .checked_mul(self.vocab_size)
            .ok_or_else(|| CodecError::InvalidData("logit batch size overflow".to_owned()))?;
        if flat_logits.len() != expected_len {
            return Err(CodecError::InvalidData(format!(
                "flat_logits length {} does not match targets.len() * vocab_size ({} * {} = {})",
                flat_logits.len(),
                targets.len(),
                self.vocab_size,
                expected_len
            )));
        }
        if let Some(&bad_tgt) = targets
            .iter()
            .find(|&&tgt| usize::from(tgt) >= self.vocab_size)
        {
            return Err(CodecError::InvalidData(format!(
                "target token {} out of bounds for vocab_size {}",
                bad_tgt, self.vocab_size
            )));
        }

        let tx = self.tx.as_ref().ok_or_else(|| {
            CodecError::InvalidData("async encoder handle already finished".to_owned())
        })?;
        if tx
            .send(WorkerMsg::EncodeBatch {
                flat_logits,
                targets,
            })
            .is_err()
        {
            self.check_latched_error()?;
            return Err(CodecError::InvalidData(
                "async encoder worker terminated unexpectedly".to_owned(),
            ));
        }
        Ok(())
    }

    /// Drains all prior queued batches, flushes the underlying bit stream, and returns a
    /// consistent [`EncoderSnapshot`].
    pub(crate) fn snapshot(&mut self) -> Result<EncoderSnapshot, CodecError> {
        self.check_latched_error()?;
        let tx = self.tx.as_ref().ok_or_else(|| {
            CodecError::InvalidData("async encoder handle already finished".to_owned())
        })?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx.send(WorkerMsg::Snapshot(reply_tx)).is_err() {
            self.check_latched_error()?;
            return Err(CodecError::InvalidData(
                "async encoder worker terminated unexpectedly".to_owned(),
            ));
        }
        match reply_rx.recv() {
            Ok(res) => res,
            Err(_) => {
                self.check_latched_error()?;
                Err(CodecError::InvalidData(
                    "async encoder worker dropped snapshot reply".to_owned(),
                ))
            }
        }
    }

    /// Drains all prior queued batches, stops the worker thread, and returns the inner
    /// [`ArithmeticEncoder`] along with the total accumulated cross-entropy in nats.
    pub(crate) fn finish(
        mut self,
    ) -> Result<(ArithmeticEncoder<BufWriter<File>>, f64), CodecError> {
        self.check_latched_error()?;
        let tx = self.tx.take().ok_or_else(|| {
            CodecError::InvalidData("async encoder handle already finished".to_owned())
        })?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if tx.send(WorkerMsg::Finish(reply_tx)).is_err() {
            drop(tx);
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
            self.check_latched_error()?;
            return Err(CodecError::InvalidData(
                "async encoder worker terminated unexpectedly".to_owned(),
            ));
        }
        drop(tx);

        let result = match reply_rx.recv() {
            Ok(res) => res,
            Err(_) => {
                self.check_latched_error()?;
                Err(CodecError::InvalidData(
                    "async encoder worker dropped finish reply".to_owned(),
                ))
            }
        };
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        result
    }
}

impl Drop for AsyncEncoderHandle {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{Read, Seek, SeekFrom, Write};

    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use tempfile::NamedTempFile;
    use tufazip_arith::{BitOutputStream, DEFAULT_STATE_BITS};

    fn make_batches(
        seed: u64,
        vocab_size: usize,
        batch_lengths: &[usize],
    ) -> Vec<(Vec<f32>, Vec<u16>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut batches = Vec::with_capacity(batch_lengths.len());
        for &len in batch_lengths {
            let mut flat_logits = Vec::with_capacity(len * vocab_size);
            let mut targets = Vec::with_capacity(len);
            for _ in 0..len {
                for _ in 0..vocab_size {
                    flat_logits.push(rng.random_range(-6.0f32..6.0f32));
                }
                targets.push(rng.random_range(0..vocab_size as u16));
            }
            batches.push((flat_logits, targets));
        }
        batches
    }

    fn read_all_bytes(file: &mut File) -> Vec<u8> {
        file.seek(SeekFrom::Start(0)).unwrap();
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).unwrap();
        buf
    }

    #[test]
    fn async_encoder_matches_sync_bit_for_bit() {
        let vocab_size = 257;
        let batches = make_batches(42, vocab_size, &[17, 64, 1, 128, 33]);

        let sync_tmp = NamedTempFile::new().unwrap();
        let async_tmp = NamedTempFile::new().unwrap();

        let mut sync_enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(sync_tmp.reopen().unwrap())),
        )
        .unwrap();
        let async_enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(async_tmp.reopen().unwrap())),
        )
        .unwrap();

        let mut handle = AsyncEncoderHandle::spawn(async_enc, vocab_size, 2);

        let mut sync_nats = 0.0f64;
        let mut freq_buf = vec![0u32; vocab_size];
        for (flat_logits, targets) in &batches {
            for (row, &tgt) in flat_logits.chunks_exact(vocab_size).zip(targets.iter()) {
                make_freq_table_into(row, &mut freq_buf);
                sync_enc.write(&freq_buf, usize::from(tgt)).unwrap();
            }
            sync_nats += cross_entropy_sum_flat(flat_logits, vocab_size, targets);
            handle
                .submit_batch(flat_logits.clone(), targets.clone())
                .unwrap();
        }

        let (async_enc_out, async_nats) = handle.finish().unwrap();
        let mut sync_writer = sync_enc.into_inner().unwrap();
        sync_writer.flush().unwrap();
        let mut async_writer = async_enc_out.into_inner().unwrap();
        async_writer.flush().unwrap();

        let sync_bytes = read_all_bytes(&mut sync_tmp.reopen().unwrap());
        let async_bytes = read_all_bytes(&mut async_tmp.reopen().unwrap());

        assert_eq!(sync_bytes, async_bytes);
        assert!(!sync_bytes.is_empty());
        assert!(
            (sync_nats - async_nats).abs() < 1e-9,
            "sync_nats={sync_nats}, async_nats={async_nats}"
        );
    }

    #[test]
    fn snapshot_restores_mid_stream_with_bit_exact_parity() {
        let vocab_size = 128;
        let phase1 = make_batches(101, vocab_size, &[15, 29, 7]);
        let phase2 = make_batches(202, vocab_size, &[22, 11, 40]);

        // Full synchronous reference over phase1 + phase2.
        let ref_tmp = NamedTempFile::new().unwrap();
        let mut ref_enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(ref_tmp.reopen().unwrap())),
        )
        .unwrap();
        let mut freq_buf = vec![0u32; vocab_size];
        let mut ref_nats = 0.0f64;
        for (flat_logits, targets) in phase1.iter().chain(phase2.iter()) {
            for (row, &tgt) in flat_logits.chunks_exact(vocab_size).zip(targets.iter()) {
                make_freq_table_into(row, &mut freq_buf);
                ref_enc.write(&freq_buf, usize::from(tgt)).unwrap();
            }
            ref_nats += cross_entropy_sum_flat(flat_logits, vocab_size, targets);
        }
        ref_enc.into_inner().unwrap().flush().unwrap();
        let expected_bytes = read_all_bytes(&mut ref_tmp.reopen().unwrap());

        // Async encoder runs phase1, snapshots, then continues with phase2.
        let async_tmp = NamedTempFile::new().unwrap();
        let async_enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(async_tmp.reopen().unwrap())),
        )
        .unwrap();
        let mut handle = AsyncEncoderHandle::spawn(async_enc, vocab_size, 2);

        for (flat_logits, targets) in &phase1 {
            handle
                .submit_batch(flat_logits.clone(), targets.clone())
                .unwrap();
        }
        let snap = handle.snapshot().unwrap();

        // Copy the flushed prefix bytes at snapshot time into a separate file to test resume.
        let prefix_len = snap.bit_out_state.file_position as usize;
        let prefix_bytes = read_all_bytes(&mut async_tmp.reopen().unwrap());
        assert!(prefix_bytes.len() >= prefix_len);

        let resumed_tmp = NamedTempFile::new().unwrap();
        {
            let mut f = resumed_tmp.reopen().unwrap();
            f.write_all(&prefix_bytes[..prefix_len]).unwrap();
            f.flush().unwrap();
        }
        let mut resumed_enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(resumed_tmp.reopen().unwrap())),
        )
        .unwrap();
        resumed_enc.restore_state(snap.encoder_state).unwrap();
        resumed_enc
            .bit_stream_mut()
            .restore_file_state(snap.bit_out_state)
            .unwrap();

        let mut phase2_nats = 0.0f64;
        for (flat_logits, targets) in &phase2 {
            for (row, &tgt) in flat_logits.chunks_exact(vocab_size).zip(targets.iter()) {
                make_freq_table_into(row, &mut freq_buf);
                resumed_enc.write(&freq_buf, usize::from(tgt)).unwrap();
            }
            phase2_nats += cross_entropy_sum_flat(flat_logits, vocab_size, targets);
            handle
                .submit_batch(flat_logits.clone(), targets.clone())
                .unwrap();
        }
        resumed_enc.into_inner().unwrap().flush().unwrap();
        let resumed_bytes = read_all_bytes(&mut resumed_tmp.reopen().unwrap());

        let (async_enc_out, async_total_nats) = handle.finish().unwrap();
        async_enc_out.into_inner().unwrap().flush().unwrap();
        let async_bytes = read_all_bytes(&mut async_tmp.reopen().unwrap());

        assert_eq!(resumed_bytes, expected_bytes);
        assert_eq!(async_bytes, expected_bytes);
        assert!((snap.accumulated_nats + phase2_nats - ref_nats).abs() < 1e-9);
        assert!((async_total_nats - ref_nats).abs() < 1e-9);
    }

    #[test]
    fn early_drop_does_not_deadlock_or_panic() {
        let vocab_size = 64;
        let batches = make_batches(7, vocab_size, &[32, 32, 32, 32, 32, 32]);
        let tmp = NamedTempFile::new().unwrap();
        let enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(tmp.reopen().unwrap())),
        )
        .unwrap();

        let mut handle = AsyncEncoderHandle::spawn(enc, vocab_size, 2);
        for (flat_logits, targets) in batches {
            handle.submit_batch(flat_logits, targets).unwrap();
        }
        drop(handle);
    }

    #[test]
    fn submit_batch_validates_dimensions_and_targets() {
        let vocab_size = 16;
        let tmp = NamedTempFile::new().unwrap();
        let enc = ArithmeticEncoder::new(
            DEFAULT_STATE_BITS,
            BitOutputStream::new(BufWriter::new(tmp.reopen().unwrap())),
        )
        .unwrap();
        let mut handle = AsyncEncoderHandle::spawn(enc, vocab_size, 1);

        let err_len = handle.submit_batch(vec![0.0; 10], vec![1]).unwrap_err();
        assert!(matches!(err_len, CodecError::InvalidData(_)));

        let err_tgt = handle
            .submit_batch(vec![0.0; vocab_size], vec![vocab_size as u16])
            .unwrap_err();
        assert!(matches!(err_tgt, CodecError::InvalidData(_)));
    }
}
