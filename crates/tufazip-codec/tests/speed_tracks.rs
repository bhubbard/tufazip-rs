//! End-to-end integration tests for all four speed & scalability tracks:
//! 1. KV-cached `K`-token online stride (`online_update_len > 1`) + checkpoint resume
//! 2. `beta1 = 0.0` Adam (skipping `m`) + Metal fused GPU ops/Adam
//! 3. Async-pipelined arithmetic coding (`CodingPipeline::Async` bit-exact with `Sync`)
//! 4. `TZC1` chunked streaming (sequential + parallel chunks) & legacy `u32` compatibility

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use tufazip_codec::{
    detect_stream_format, inspect_token_file_len, run_codec, CodecConfig, CodecMode,
    CodingPipeline, ComputeDType, DeviceChoice, RunOutcome, StreamFormat,
};
use tufazip_preprocess::{read_tokens_be16, write_tokens_be16};

fn synthetic_tokens(len: usize, vocab: usize) -> Vec<u16> {
    (0..len)
        .map(|i| ((i * 13 + (i / 5) * 7 + (i % 11) * 3) % vocab) as u16)
        .collect()
}

fn tiny_kv_cfg(vocab_size: usize, online_update_len: usize) -> CodecConfig {
    let mut cfg = CodecConfig::tiny(vocab_size);
    cfg.model.n_layer = 2;
    cfg.model.d_model = 32;
    cfg.model.n_head = 2;
    cfg.model.d_inner = 64;
    cfg.model.ctx_len = 32;
    cfg.model.dropout = 0.0;
    cfg.batch_size = 4;
    cfg.block_len = 64;
    cfg.retrain.period = 0;
    cfg.optim.beta1 = 0.0;
    cfg.online_update_len = online_update_len;
    cfg.device = DeviceChoice::Cpu;
    cfg.dtype = ComputeDType::Fp32;
    cfg
}

#[test]
fn kv_cache_stride_lossless_roundtrip_cpu() {
    let dir = tempfile::tempdir().unwrap();
    let tokens = synthetic_tokens(192, 48);
    let in_pp = dir.path().join("in.pp");
    write_tokens_be16(&in_pp, &tokens).unwrap();

    for k in [4usize, 8, 16] {
        let comp_bin = dir.path().join(format!("comp_{k}.bin"));
        let dec_pp = dir.path().join(format!("dec_{k}.pp"));
        let cfg = tiny_kv_cfg(48, k);

        let comp = match run_codec(
            &in_pp,
            &comp_bin,
            &cfg,
            CodecMode::Compress,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap()
        {
            RunOutcome::Completed(s) => s,
            RunOutcome::RequeueRequested { .. } => panic!("unexpected requeue"),
        };
        assert_eq!(comp.original_tokens, tokens.len());
        assert_eq!(comp.symbols, tokens.len());

        let dec = match run_codec(
            &comp_bin,
            &dec_pp,
            &cfg,
            CodecMode::Decompress,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap()
        {
            RunOutcome::Completed(s) => s,
            RunOutcome::RequeueRequested { .. } => panic!("unexpected requeue"),
        };
        assert_eq!(dec.original_tokens, tokens.len());

        let decoded = read_tokens_be16(&dec_pp).unwrap();
        assert_eq!(decoded, tokens, "roundtrip mismatch for k={k}");
    }
}

#[test]
fn kv_cache_stride_checkpoint_resume_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt_dir = dir.path().join("ckpt");
    let tokens = synthetic_tokens(256, 48);
    let in_pp = dir.path().join("in.pp");
    let comp_bin = dir.path().join("comp.bin");
    let dec_pp = dir.path().join("dec.pp");
    write_tokens_be16(&in_pp, &tokens).unwrap();

    let mut cfg = tiny_kv_cfg(48, 8);
    cfg.checkpoint_dir = Some(ckpt_dir.clone());
    cfg.checkpoint_every_blocks = 1;
    cfg.stop_after_blocks = Some(1);

    let first = run_codec(
        &in_pp,
        &comp_bin,
        &cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert!(matches!(first, RunOutcome::RequeueRequested { .. }));

    cfg.stop_after_blocks = None;
    let resumed = run_codec(
        &in_pp,
        &comp_bin,
        &cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert!(matches!(resumed, RunOutcome::Completed(_)));

    let mut dec_cfg = tiny_kv_cfg(48, 8);
    dec_cfg.checkpoint_dir = None;
    let dec = run_codec(
        &comp_bin,
        &dec_pp,
        &dec_cfg,
        CodecMode::Decompress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert!(matches!(dec, RunOutcome::Completed(_)));
    assert_eq!(read_tokens_be16(&dec_pp).unwrap(), tokens);
}

#[test]
fn async_coding_bit_exact_with_sync_coding() {
    let dir = tempfile::tempdir().unwrap();
    let tokens = synthetic_tokens(128, 48);
    let in_pp = dir.path().join("in.pp");
    let async_bin = dir.path().join("async.bin");
    let sync_bin = dir.path().join("sync.bin");
    let dec_pp = dir.path().join("dec.pp");
    write_tokens_be16(&in_pp, &tokens).unwrap();

    let mut async_cfg = tiny_kv_cfg(48, 8);
    async_cfg.coding_pipeline = CodingPipeline::Async;
    let mut sync_cfg = tiny_kv_cfg(48, 8);
    sync_cfg.coding_pipeline = CodingPipeline::Sync;

    let s_async = match run_codec(
        &in_pp,
        &async_bin,
        &async_cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap()
    {
        RunOutcome::Completed(s) => s,
        RunOutcome::RequeueRequested { .. } => panic!("unexpected requeue"),
    };
    let s_sync = match run_codec(
        &in_pp,
        &sync_bin,
        &sync_cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap()
    {
        RunOutcome::Completed(s) => s,
        RunOutcome::RequeueRequested { .. } => panic!("unexpected requeue"),
    };

    assert_eq!(
        std::fs::read(&async_bin).unwrap(),
        std::fs::read(&sync_bin).unwrap()
    );
    assert!(
        (s_async.modeled_bits - s_sync.modeled_bits).abs() < 1e-4,
        "modeled_bits mismatch: {} vs {}",
        s_async.modeled_bits,
        s_sync.modeled_bits
    );

    run_codec(
        &async_bin,
        &dec_pp,
        &async_cfg,
        CodecMode::Decompress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert_eq!(read_tokens_be16(&dec_pp).unwrap(), tokens);
}

#[test]
fn chunked_tzc1_streaming_roundtrip_and_legacy_compat() {
    let dir = tempfile::tempdir().unwrap();
    let tokens = synthetic_tokens(300, 48);
    let in_pp = dir.path().join("in.pp");
    write_tokens_be16(&in_pp, &tokens).unwrap();
    assert_eq!(inspect_token_file_len(&in_pp).unwrap(), 300);

    for parallel in [1usize, 2] {
        let comp_bin = dir.path().join(format!("chunked_p{parallel}.tzc"));
        let dec_pp = dir.path().join(format!("dec_p{parallel}.pp"));

        let mut cfg = tiny_kv_cfg(48, 4);
        cfg.chunk_tokens = Some(128);
        cfg.parallel_chunks = parallel;

        run_codec(
            &in_pp,
            &comp_bin,
            &cfg,
            CodecMode::Compress,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let mut f = std::fs::File::open(&comp_bin).unwrap();
        let fmt = detect_stream_format(&mut f).unwrap();
        match fmt {
            StreamFormat::ChunkedV1(h) => {
                assert_eq!(h.total_tokens, 300);
                assert_eq!(h.chunk_size_tokens, 128);
                assert_eq!(h.online_update_len, 4);
                assert_eq!(h.num_chunks, 3);
            }
            StreamFormat::LegacyU32 { .. } => panic!("expected TZC1 chunked format"),
        }

        // Decompress with default online_update_len=1 to verify header's online_update_len=4 is honored.
        let mut dec_cfg = tiny_kv_cfg(48, 1);
        dec_cfg.parallel_chunks = parallel;
        run_codec(
            &comp_bin,
            &dec_pp,
            &dec_cfg,
            CodecMode::Decompress,
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert_eq!(read_tokens_be16(&dec_pp).unwrap(), tokens);
    }

    // Verify legacy u32 format still auto-detects and decompresses cleanly.
    let legacy_bin = dir.path().join("legacy.bin");
    let legacy_dec_pp = dir.path().join("legacy_dec.pp");
    let legacy_cfg = tiny_kv_cfg(48, 1);
    run_codec(
        &in_pp,
        &legacy_bin,
        &legacy_cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let mut lf = std::fs::File::open(&legacy_bin).unwrap();
    assert!(matches!(
        detect_stream_format(&mut lf).unwrap(),
        StreamFormat::LegacyU32 { original_len: 300 }
    ));
    run_codec(
        &legacy_bin,
        &legacy_dec_pp,
        &legacy_cfg,
        CodecMode::Decompress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    assert_eq!(read_tokens_be16(&legacy_dec_pp).unwrap(), tokens);
}

#[cfg(feature = "metal")]
#[test]
fn metal_kv_cache_and_fused_adam_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let tokens = synthetic_tokens(192, 48);
    let in_pp = dir.path().join("in.pp");
    let comp_bin = dir.path().join("metal.bin");
    let dec_pp = dir.path().join("metal_dec.pp");
    write_tokens_be16(&in_pp, &tokens).unwrap();

    let mut cfg = tiny_kv_cfg(48, 8);
    cfg.device = DeviceChoice::Metal;
    cfg.coding_pipeline = CodingPipeline::Async;
    // Use d_head=32 so Metal SDPA fused kernel is exercised too!
    cfg.model.d_model = 64;
    cfg.model.n_head = 2;
    cfg.model.d_inner = 128;

    run_codec(
        &in_pp,
        &comp_bin,
        &cfg,
        CodecMode::Compress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    run_codec(
        &comp_bin,
        &dec_pp,
        &cfg,
        CodecMode::Decompress,
        Arc::new(AtomicBool::new(false)),
    )
    .unwrap();

    assert_eq!(read_tokens_be16(&dec_pp).unwrap(), tokens);
}
