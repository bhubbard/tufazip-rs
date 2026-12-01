use candle_core::{CpuStorage, CustomOp2, DType, Layout, Shape, Tensor, D};

use crate::error::CodecError;

fn rms_norm_fallback(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor, CodecError> {
    let x_dtype = x.dtype();
    let internal_dtype = match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        d => d,
    };
    let hidden_size = x.dim(D::Minus1)?;
    let x_f = x.to_dtype(internal_dtype)?;
    let norm_x = (x_f.sqr()?.sum_keepdim(D::Minus1)? / hidden_size as f64)?;
    let x_normed = x_f.broadcast_div(&(norm_x + eps)?.sqrt()?)?;
    Ok(x_normed.to_dtype(x_dtype)?.broadcast_mul(weight)?)
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "metal"),
    expect(dead_code, reason = "constructed only when metal feature is enabled")
)]
struct FusedMetalRmsNorm {
    eps: f64,
}

impl CustomOp2 for FusedMetalRmsNorm {
    fn name(&self) -> &'static str {
        "fused-metal-rms-norm"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "FusedMetalRmsNorm is only intended for Metal tensors".to_owned(),
        ))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;

        if !(l1.is_contiguous() && l2.is_contiguous()) {
            candle_core::bail!("Non-contiguous rmsnorm is not supported by FusedMetalRmsNorm");
        }
        let name = match (s1.dtype(), s2.dtype()) {
            (DType::F32, DType::F32) => "rmsnorm_f32",
            (DType::F16, DType::F16) => "rmsnorm_f16",
            (DType::BF16, DType::BF16) => "rmsnorm_bf16",
            (dt1, dt2) => {
                candle_core::bail!("FusedMetalRmsNorm does not support dtypes {dt1:?} and {dt2:?}")
            }
        };

        let rank = l1.shape().rank();
        if rank == 0 {
            candle_core::bail!("FusedMetalRmsNorm requires rank >= 1");
        }
        let last_dim = l1.dims()[rank - 1];
        let elem_count = l1.shape().elem_count();
        let device = s1.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("fused_metal_rmsnorm");
        let kernels = device.kernels();

        let output = device
            .new_buffer_builder()
            .with_size_for(elem_count, s1.dtype())
            .with_label("fused_metal_rmsnorm_out")
            .build()?;

        candle_metal_kernels::call_rms_norm(
            device.metal_device(),
            &encoder,
            kernels,
            name,
            elem_count,
            last_dim,
            self.eps as f32,
            s1.buffer(),
            l1.start_offset() * s1.dtype().size_in_bytes(),
            s2.buffer(),
            l2.start_offset() * s2.dtype().size_in_bytes(),
            &output,
        )
        .map_err(candle_core::Error::wrap)?;

        let out_storage =
            candle_core::MetalStorage::new(output, device.clone(), elem_count, s1.dtype());
        Ok((out_storage, l1.shape().clone()))
    }

    fn bwd(
        &self,
        arg1: &Tensor,
        arg2: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        let x_dtype = arg1.dtype();
        let w_dtype = arg2.dtype();
        let x = match x_dtype {
            DType::F16 | DType::BF16 => arg1.to_dtype(DType::F32)?,
            _ => arg1.clone(),
        };
        let w = match w_dtype {
            DType::F16 | DType::BF16 => arg2.to_dtype(DType::F32)?,
            _ => arg2.clone(),
        };
        let gy = match grad_res.dtype() {
            DType::F16 | DType::BF16 => grad_res.to_dtype(DType::F32)?,
            _ => grad_res.clone(),
        };

        let inv_rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?
            .sqrt()?
            .recip()?;
        let x_hat = x.broadcast_mul(&inv_rms)?;

        let u = gy.broadcast_mul(&w)?;
        let dot_mean = (&u * &x_hat)?.mean_keepdim(D::Minus1)?;
        let grad_x = (&u - x_hat.broadcast_mul(&dot_mean)?)?
            .broadcast_mul(&inv_rms)?
            .to_dtype(x_dtype)?;

        let prod = (&gy * &x_hat)?;
        let reduce_dims: Vec<usize> = (0..x.rank().saturating_sub(1)).collect();
        let grad_w = if reduce_dims.is_empty() {
            prod
        } else {
            prod.sum(reduce_dims.as_slice())?
        }
        .to_dtype(w_dtype)?;

        Ok((Some(grad_x), Some(grad_w)))
    }
}

/// Fused RMSNorm for inference/eval on contiguous GPU tensors, falling back to standard ops otherwise.
pub(crate) fn rms_norm_eval(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, CodecError> {
    if !x.device().is_cpu()
        && x.is_contiguous()
        && weight.is_contiguous()
        && x.dtype() == weight.dtype()
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return Ok(candle_nn::ops::rms_norm(x, weight, eps)?);
    }
    rms_norm_fallback(x, weight, f64::from(eps))
}

/// Differentiable fused RMSNorm for training: uses a single Metal kernel in forward on contiguous
/// Metal tensors and analytical tensor backward, falling back to standard differentiable ops otherwise.
pub(crate) fn rms_norm_train(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor, CodecError> {
    #[cfg(feature = "metal")]
    if x.device().is_metal()
        && x.is_contiguous()
        && weight.is_contiguous()
        && x.dtype() == weight.dtype()
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        let hidden_size_x = x.dim(D::Minus1)?;
        let hidden_size_w = weight.dims1()?;
        if hidden_size_x != hidden_size_w {
            return Err(CodecError::InvalidData(format!(
                "rms_norm_train shape mismatch: x={:?} weight={:?}",
                x.shape(),
                weight.shape()
            )));
        }
        return Ok(x.apply_op2(weight, FusedMetalRmsNorm { eps })?);
    }
    rms_norm_fallback(x, weight, eps)
}

/// Fused rotary positional embedding for eval on contiguous GPU tensors (`cos_half`/`sin_half`
/// shape `[seq, head_dim / 2]`), with standard fallback.
pub(crate) fn rope_eval(
    x: &Tensor,
    cos_half: &Tensor,
    sin_half: &Tensor,
) -> Result<Tensor, CodecError> {
    if !x.device().is_cpu()
        && x.is_contiguous()
        && cos_half.is_contiguous()
        && sin_half.is_contiguous()
        && x.dtype() == cos_half.dtype()
        && x.dtype() == sin_half.dtype()
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return Ok(candle_nn::rotary_emb::rope(x, cos_half, sin_half)?);
    }
    Ok(candle_nn::rotary_emb::rope_slow(x, cos_half, sin_half)?)
}

/// Fused scaled dot-product attention on Metal for supported head dimensions
/// (`32 | 64 | 96 | 128 | 256`) and contiguous `F32`/`F16`/`BF16` inputs.
/// Returns `Ok(None)` when the fast Metal SDPA kernel is inapplicable so the caller can fall back.
pub(crate) fn sdpa_eval(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    do_causal: bool,
    scale: f32,
) -> Result<Option<Tensor>, CodecError> {
    if !q.device().is_metal()
        || !q.is_contiguous()
        || !k.is_contiguous()
        || !v.is_contiguous()
        || q.dtype() != k.dtype()
        || q.dtype() != v.dtype()
        || !matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return Ok(None);
    }
    let (b_q, h_q, q_seq, d_head) = q.dims4()?;
    let (b_k, h_k, k_seq, d_k) = k.dims4()?;
    let (b_v, h_v, v_seq, d_v) = v.dims4()?;
    if b_q != b_k
        || b_q != b_v
        || h_k != h_v
        || h_k == 0
        || h_q % h_k != 0
        || k_seq != v_seq
        || d_head != d_k
        || d_head != d_v
        || q_seq == 0
        || k_seq == 0
        || (q_seq == 1 && q_seq > k_seq)
        || !matches!(d_head, 32 | 64 | 96 | 128 | 256)
    {
        return Ok(None);
    }
    let out = candle_nn::ops::sdpa(q, k, v, None, do_causal, scale, 1.0)?;
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    fn assert_close(got: &Tensor, want: &Tensor, tol: f32) {
        let g = got
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w = want
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(g.len(), w.len());
        for (i, (gv, wv)) in g.iter().zip(w.iter()).enumerate() {
            assert!(
                (gv - wv).abs() <= tol,
                "idx {i}: got {gv} vs want {wv} (diff {})",
                (gv - wv).abs()
            );
        }
    }

    #[test]
    fn rms_norm_eval_and_train_cpu_match_reference() {
        let x_var = Var::from_slice(
            &[0.5f32, -1.2, 0.3, 2.1, -0.4, 0.9, 1.7, -0.8],
            (2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let w_var = Var::from_slice(&[1.1f32, 0.9, 1.3, 0.7], 4, &Device::Cpu).unwrap();

        let ref_x_var = Var::from_tensor(x_var.as_tensor()).unwrap();
        let ref_w_var = Var::from_tensor(w_var.as_tensor()).unwrap();

        let y_eval = rms_norm_eval(x_var.as_tensor(), w_var.as_tensor(), 1e-5).unwrap();
        let y_train = rms_norm_train(x_var.as_tensor(), w_var.as_tensor(), 1e-5).unwrap();
        let y_ref = rms_norm_fallback(ref_x_var.as_tensor(), ref_w_var.as_tensor(), 1e-5).unwrap();

        assert_close(&y_eval, &y_ref, 1e-5);
        assert_close(&y_train, &y_ref, 1e-5);

        let grads_train = y_train
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let grads_ref = y_ref.sqr().unwrap().sum_all().unwrap().backward().unwrap();

        assert_close(
            grads_train.get(&x_var).unwrap(),
            grads_ref.get(&ref_x_var).unwrap(),
            1e-4,
        );
        assert_close(
            grads_train.get(&w_var).unwrap(),
            grads_ref.get(&ref_w_var).unwrap(),
            1e-4,
        );
    }

    #[test]
    fn rope_eval_cpu_matches_reference() {
        let x = Tensor::from_slice(
            &[
                1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, -2.0, 0.2, 0.4, 0.6, 0.8, -0.3, 0.7, -1.1,
                1.3,
            ],
            (1, 2, 2, 4),
            &Device::Cpu,
        )
        .unwrap();
        let cos = Tensor::from_slice(&[1.0f32, 0.5, 0.8, 0.6], (2, 2), &Device::Cpu).unwrap();
        let sin = Tensor::from_slice(&[0.0f32, 0.866, 0.6, 0.8], (2, 2), &Device::Cpu).unwrap();

        let got = rope_eval(&x, &cos, &sin).unwrap();
        let want = candle_nn::rotary_emb::rope_slow(&x, &cos, &sin).unwrap();
        assert_close(&got, &want, 1e-5);
    }

    #[test]
    fn sdpa_eval_cpu_returns_none() {
        let q = Tensor::zeros((1, 2, 4, 32), DType::F32, &Device::Cpu).unwrap();
        let k = Tensor::zeros((1, 2, 4, 32), DType::F32, &Device::Cpu).unwrap();
        let v = Tensor::zeros((1, 2, 4, 32), DType::F32, &Device::Cpu).unwrap();
        assert!(sdpa_eval(&q, &k, &v, true, 1.0 / (32.0f32).sqrt())
            .unwrap()
            .is_none());
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_fused_ops_match_reference() {
        let Ok(dev) = Device::new_metal(0) else {
            return;
        };

        // 1. rms_norm_eval + rms_norm_train (forward & backward)
        let x_data: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let w_data: Vec<f32> = vec![1.2, 0.8, 1.05, 0.95, 1.1, 0.7, 1.3, 0.85];
        let x_var = Var::from_slice(&x_data, (2, 8), &dev).unwrap();
        let w_var = Var::from_slice(&w_data, 8, &dev).unwrap();
        let ref_x_var = Var::from_slice(&x_data, (2, 8), &Device::Cpu).unwrap();
        let ref_w_var = Var::from_slice(&w_data, 8, &Device::Cpu).unwrap();

        let y_eval = rms_norm_eval(x_var.as_tensor(), w_var.as_tensor(), 1e-5).unwrap();
        let y_train = rms_norm_train(x_var.as_tensor(), w_var.as_tensor(), 1e-5).unwrap();
        let y_ref = rms_norm_fallback(ref_x_var.as_tensor(), ref_w_var.as_tensor(), 1e-5).unwrap();

        assert_close(&y_eval, &y_ref, 1e-4);
        assert_close(&y_train, &y_ref, 1e-4);

        let weight_loss = Tensor::from_slice(
            &(0..16).map(|i| (i as f32 + 1.0) * 0.1).collect::<Vec<_>>(),
            (2, 8),
            &dev,
        )
        .unwrap();
        let weight_loss_cpu = weight_loss.to_device(&Device::Cpu).unwrap();

        let grads_train = (y_train * &weight_loss)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        let grads_ref = (y_ref * &weight_loss_cpu)
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();

        assert_close(
            grads_train.get(&x_var).unwrap(),
            grads_ref.get(&ref_x_var).unwrap(),
            1e-4,
        );
        assert_close(
            grads_train.get(&w_var).unwrap(),
            grads_ref.get(&ref_w_var).unwrap(),
            1e-4,
        );

        // 2. rope_eval
        let rope_x_data: Vec<f32> = (0..32).map(|i| (i as f32 - 15.0) * 0.1).collect();
        let cos_data: Vec<f32> = (0..8).map(|i| (i as f32 * 0.3).cos()).collect();
        let sin_data: Vec<f32> = (0..8).map(|i| (i as f32 * 0.3).sin()).collect();
        let rx_gpu = Tensor::from_slice(&rope_x_data, (1, 2, 2, 8), &dev).unwrap();
        let cos_gpu = Tensor::from_slice(&cos_data, (2, 4), &dev).unwrap();
        let sin_gpu = Tensor::from_slice(&sin_data, (2, 4), &dev).unwrap();
        let rx_cpu = Tensor::from_slice(&rope_x_data, (1, 2, 2, 8), &Device::Cpu).unwrap();
        let cos_cpu = Tensor::from_slice(&cos_data, (2, 4), &Device::Cpu).unwrap();
        let sin_cpu = Tensor::from_slice(&sin_data, (2, 4), &Device::Cpu).unwrap();

        let rope_got = rope_eval(&rx_gpu, &cos_gpu, &sin_gpu).unwrap();
        let rope_want = candle_nn::rotary_emb::rope_slow(&rx_cpu, &cos_cpu, &sin_cpu).unwrap();
        assert_close(&rope_got, &rope_want, 1e-4);

        // 3. sdpa_eval (causal, head_dim = 32)
        let (b, h, s, d) = (1usize, 2usize, 4usize, 32usize);
        let qkv_len = b * h * s * d;
        let q_data: Vec<f32> = (0..qkv_len)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let k_data: Vec<f32> = (0..qkv_len)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let v_data: Vec<f32> = (0..qkv_len)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
            .collect();

        let q_gpu = Tensor::from_slice(&q_data, (b, h, s, d), &dev).unwrap();
        let k_gpu = Tensor::from_slice(&k_data, (b, h, s, d), &dev).unwrap();
        let v_gpu = Tensor::from_slice(&v_data, (b, h, s, d), &dev).unwrap();
        let scale = 1.0 / (d as f32).sqrt();

        let sdpa_got = sdpa_eval(&q_gpu, &k_gpu, &v_gpu, true, scale)
            .unwrap()
            .expect("sdpa_eval should succeed on Metal for d_head=32");

        let q_cpu = Tensor::from_slice(&q_data, (b, h, s, d), &Device::Cpu).unwrap();
        let k_cpu = Tensor::from_slice(&k_data, (b, h, s, d), &Device::Cpu).unwrap();
        let v_cpu = Tensor::from_slice(&v_data, (b, h, s, d), &Device::Cpu).unwrap();
        let att =
            (q_cpu.matmul(&k_cpu.transpose(2, 3).unwrap()).unwrap() * f64::from(scale)).unwrap();
        let mask_data: Vec<f32> = (0..s)
            .flat_map(|r| (0..s).map(move |c| if c <= r { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        let mask = Tensor::from_slice(&mask_data, (1, 1, s, s), &Device::Cpu).unwrap();
        let att = att.broadcast_add(&mask).unwrap();
        let probs = candle_nn::ops::softmax_last_dim(&att).unwrap();
        let sdpa_want = probs.matmul(&v_cpu).unwrap();

        assert_close(&sdpa_got, &sdpa_want, 1e-4);
    }
}
