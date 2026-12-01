use candle_core::Tensor;

use crate::error::CodecError;

/// Per-layer cached key and value tensors (`[batch, n_head, cached_seq, d_head]`).
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    k: Option<Tensor>,
    v: Option<Tensor>,
}

impl LayerKvCache {
    /// Appends new key and value tensors along sequence dimension `2` (`[batch, n_head, seq, d_head]`).
    ///
    /// Both `k_new` and `v_new` are detached from any autograd graph before caching.
    /// Returns the full concatenated `(k_all, v_all)` tensors for attention.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Candle`] if concatenation fails or [`CodecError::InvalidData`] if
    /// the layer cache has inconsistent `k`/`v` state.
    pub fn append(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
    ) -> Result<(Tensor, Tensor), CodecError> {
        let k_new = k_new.detach();
        let v_new = v_new.detach();
        let (k_all, v_all) = match (&self.k, &self.v) {
            (Some(k_prev), Some(v_prev)) => (
                Tensor::cat(&[k_prev, &k_new], 2)?,
                Tensor::cat(&[v_prev, &v_new], 2)?,
            ),
            (None, None) => (k_new, v_new),
            _ => {
                return Err(CodecError::InvalidData(
                    "inconsistent layer KV cache state: only one of K or V is populated".to_owned(),
                ));
            }
        };
        self.k = Some(k_all.clone());
        self.v = Some(v_all.clone());
        Ok((k_all, v_all))
    }

    fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }
}

/// Key-value cache across all executed transformer layers for incremental inference.
#[derive(Debug, Clone)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
    seq_len: usize,
}

impl KvCache {
    /// Allocates an empty KV cache for `n_executed_layers` executed transformer blocks.
    #[must_use]
    pub fn new(n_executed_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); n_executed_layers],
            seq_len: 0,
        }
    }

    /// Returns the number of cached token positions currently stored.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns `true` if no token positions are currently cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Drops all cached layer tensors and resets `seq_len` to `0`.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
        self.seq_len = 0;
    }

    pub(crate) fn layers_len(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn layer_mut(&mut self, idx: usize) -> Result<&mut LayerKvCache, CodecError> {
        let n_layers = self.layers.len();
        self.layers.get_mut(idx).ok_or_else(|| {
            CodecError::InvalidData(format!(
                "KV cache layer index {idx} out of bounds for {n_layers} layers"
            ))
        })
    }

    pub(crate) fn set_seq_len(&mut self, seq_len: usize) {
        self.seq_len = seq_len;
    }
}
