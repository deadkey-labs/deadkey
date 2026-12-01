//! PyO3 native Python extension `_deadkey_core` wrapping `deadkey-core`.

use deadkey_core::{
    blake2s_128, blake2s_128_keyed, correlated_fuse_frames_v2, ed25519_public_key, ed25519_sign,
    ed25519_verify, ed25519_verify_batch, fuse_batch_v2, fuse_frames_v2, hdc_sim_4096,
    hdc_topk_with_crosstalk_4096, merkle_root, native_simd_caps, seal_kv_file, slot_fingerprint,
    uncertainty_to_cvec_scale, verify_kv_full, verify_kv_lazy, DKFrameV2, DKKVResult,
    EpistemicOpinion, ED25519_SEED_BYTES,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::Path;

fn parse_16(opt: Option<&[u8]>, name: &str) -> PyResult<Option<[u8; 16]>> {
    match opt {
        None => Ok(None),
        Some(b) => {
            if b.len() != 16 {
                return Err(PyValueError::new_err(format!(
                    "{name} must be exactly 16 bytes, got {}",
                    b.len()
                )));
            }
            let mut arr = [0u8; 16];
            arr.copy_from_slice(b);
            Ok(Some(arr))
        }
    }
}

fn kv_result_to_pydict<'py>(py: Python<'py>, r: &DKKVResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", r.status)?;
    d.set_item("ok", r.status == 0)?;
    d.set_item("chunk_count", r.chunk_count)?;
    d.set_item("chunks_verified", r.chunks_verified)?;
    d.set_item("chunks_failed", r.chunks_failed)?;
    d.set_item("first_bad_chunk", r.first_bad_chunk)?;
    d.set_item("threads_used", r.threads_used)?;
    d.set_item("file_size", r.file_size)?;
    d.set_item("bytes_checked", r.bytes_checked)?;
    d.set_item("first_bad_offset", r.first_bad_offset)?;
    d.set_item("elapsed_ms", (r.elapsed_ms * 1000.0).round() / 1000.0)?;
    d.set_item("throughput_gb_s", (r.throughput_gb_s * 100.0).round() / 100.0)?;
    d.set_item("merkle_root", PyBytes::new(py, &r.merkle_root))?;
    d.set_item("frame64", PyBytes::new(py, &r.frame.pack()))?;
    Ok(d)
}

#[pyfunction]
fn native_caps() -> &'static str {
    native_simd_caps()
}

#[pyfunction]
#[pyo3(signature = (data, key=None))]
fn py_blake2s_128<'py>(
    py: Python<'py>,
    data: &[u8],
    key: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = match key {
        Some(k) if !k.is_empty() => blake2s_128_keyed(data, k).map_err(PyValueError::new_err)?,
        _ => blake2s_128(data),
    };
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn py_slot_fingerprint<'py>(
    py: Python<'py>,
    namespace: &str,
    entity_type: &str,
    entity_key: &str,
    predicate: &str,
) -> Bound<'py, PyBytes> {
    let fp = slot_fingerprint(namespace, entity_type, entity_key, predicate);
    PyBytes::new(py, &fp)
}

#[pyfunction]
fn py_merkle_root<'py>(
    py: Python<'py>,
    leaves: Vec<Bound<'py, PyBytes>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut arrs = Vec::with_capacity(leaves.len());
    for l in leaves {
        let b = l.as_bytes();
        if b.len() != 16 {
            return Err(PyValueError::new_err(format!(
                "each leaf must be 16 bytes, got {}",
                b.len()
            )));
        }
        let mut a = [0u8; 16];
        a.copy_from_slice(b);
        arrs.push(a);
    }
    Ok(PyBytes::new(py, &merkle_root(&arrs)))
}

#[pyfunction]
#[pyo3(signature = (belief, disbelief, uncertainty, base_rate=0.5, timestamp_ms=0, flags=0, conformal_tau=0.0, slot_fp=None, merkle_root_bytes=None))]
fn pack_frame_v2<'py>(
    py: Python<'py>,
    belief: f32,
    disbelief: f32,
    uncertainty: f32,
    base_rate: f32,
    timestamp_ms: u64,
    flags: u16,
    conformal_tau: f32,
    slot_fp: Option<&[u8]>,
    merkle_root_bytes: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let sfp = parse_16(slot_fp, "slot_fp")?.unwrap_or([0u8; 16]);
    let mr = parse_16(merkle_root_bytes, "merkle_root")?.unwrap_or([0u8; 16]);
    let f = DKFrameV2 {
        opinion: EpistemicOpinion::normalized(belief, disbelief, uncertainty, base_rate),
        timestamp_ms,
        flags,
        conformal_tau,
        slot_fp: sfp,
        merkle_root: mr,
    };
    Ok(PyBytes::new(py, &f.pack()))
}

#[pyfunction]
fn unpack_frame_v2<'py>(py: Python<'py>, buf: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let f = DKFrameV2::unpack(buf).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("belief", f.opinion.belief)?;
    d.set_item("disbelief", f.opinion.disbelief)?;
    d.set_item("uncertainty", f.opinion.uncertainty)?;
    d.set_item("base_rate", f.opinion.base_rate)?;
    d.set_item("timestamp_ms", f.timestamp_ms)?;
    d.set_item("flags", f.flags)?;
    d.set_item("conformal_tau", f.conformal_tau)?;
    d.set_item("slot_fp", PyBytes::new(py, &f.slot_fp))?;
    d.set_item("merkle_root", PyBytes::new(py, &f.merkle_root))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (left64, right64, conflict_threshold=0.35))]
fn py_fuse_frame_v2<'py>(
    py: Python<'py>,
    left64: &[u8],
    right64: &[u8],
    conflict_threshold: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    let l = DKFrameV2::unpack(left64).map_err(PyValueError::new_err)?;
    let r = DKFrameV2::unpack(right64).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(
        py,
        &fuse_frames_v2(&l, &r, conflict_threshold).pack(),
    ))
}

#[pyfunction]
#[pyo3(signature = (left64, right64, rho=0.35, conflict_threshold=0.35))]
fn py_correlated_fuse_frame_v2<'py>(
    py: Python<'py>,
    left64: &[u8],
    right64: &[u8],
    rho: f32,
    conflict_threshold: f32,
) -> PyResult<Bound<'py, PyBytes>> {
    let l = DKFrameV2::unpack(left64).map_err(PyValueError::new_err)?;
    let r = DKFrameV2::unpack(right64).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(
        py,
        &correlated_fuse_frames_v2(&l, &r, rho, conflict_threshold).pack(),
    ))
}

#[pyfunction]
fn py_fuse_batch_v2<'py>(
    py: Python<'py>,
    left_buf: &[u8],
    right_buf: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .detach(|| fuse_batch_v2(left_buf, right_buf))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (uncertainty, u_threshold=0.25, s_max=2.4))]
fn py_uncertainty_to_cvec_scale(uncertainty: f32, u_threshold: f32, s_max: f32) -> f32 {
    uncertainty_to_cvec_scale(uncertainty, u_threshold, s_max)
}

#[pyfunction]
fn py_hdc_sim_4096(a: &[u8], b: &[u8]) -> PyResult<f32> {
    hdc_sim_4096(a, b).map_err(PyValueError::new_err)
}

#[pyfunction]
fn py_hdc_topk_crosstalk_4096(
    py: Python<'_>,
    query: &[u8],
    corpus: &[u8],
    k: usize,
) -> PyResult<(Vec<(usize, f32)>, f32, f32)> {
    py.detach(|| hdc_topk_with_crosstalk_4096(query, corpus, k))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (kv_path, sidecar_path, chunk_size=4194304, slot_id=0, token_count=0, cvec_scale=0.0, half_life_s=14400.0, model_fp=None, memory_epoch_fp=None, slot_fp=None, secret_key=None, num_threads=0))]
#[allow(clippy::too_many_arguments)]
fn py_seal_kv_file<'py>(
    py: Python<'py>,
    kv_path: &str,
    sidecar_path: &str,
    chunk_size: u32,
    slot_id: u32,
    token_count: u32,
    cvec_scale: f32,
    half_life_s: f32,
    model_fp: Option<&[u8]>,
    memory_epoch_fp: Option<&[u8]>,
    slot_fp: Option<&[u8]>,
    secret_key: Option<&[u8]>,
    num_threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mfp = parse_16(model_fp, "model_fp")?.unwrap_or([0u8; 16]);
    let ep = parse_16(memory_epoch_fp, "memory_epoch_fp")?.unwrap_or([0u8; 16]);
    let sfp = parse_16(slot_fp, "slot_fp")?.unwrap_or([0u8; 16]);
    let key_vec = secret_key.unwrap_or(&[]).to_vec();
    let kv_s = kv_path.to_string();
    let sc_s = sidecar_path.to_string();

    let res = py.detach(move || {
        seal_kv_file(
            Path::new(&kv_s),
            Path::new(&sc_s),
            chunk_size,
            slot_id,
            token_count,
            cvec_scale,
            half_life_s,
            mfp,
            ep,
            sfp,
            &key_vec,
            num_threads,
        )
    });
    kv_result_to_pydict(py, &res)
}

#[pyfunction]
#[pyo3(signature = (kv_path, sidecar_path, expected_model_fp=None, expected_epoch_fp=None, expected_cvec_scale=None, spot_chunks=4, challenge_seed=1, max_age_s=None, now_ms=0, secret_key=None))]
#[allow(clippy::too_many_arguments)]
fn py_verify_kv_lazy<'py>(
    py: Python<'py>,
    kv_path: &str,
    sidecar_path: &str,
    expected_model_fp: Option<&[u8]>,
    expected_epoch_fp: Option<&[u8]>,
    expected_cvec_scale: Option<f32>,
    spot_chunks: u32,
    challenge_seed: u64,
    max_age_s: Option<f64>,
    now_ms: u64,
    secret_key: Option<&[u8]>,
) -> PyResult<Bound<'py, PyDict>> {
    let mfp = parse_16(expected_model_fp, "expected_model_fp")?;
    let ep = parse_16(expected_epoch_fp, "expected_epoch_fp")?;
    let key_vec = secret_key.unwrap_or(&[]).to_vec();
    let kv_s = kv_path.to_string();
    let sc_s = sidecar_path.to_string();

    let res = py.detach(move || {
        verify_kv_lazy(
            Path::new(&kv_s),
            Path::new(&sc_s),
            mfp,
            ep,
            expected_cvec_scale,
            spot_chunks,
            challenge_seed,
            max_age_s,
            now_ms,
            &key_vec,
        )
    });
    kv_result_to_pydict(py, &res)
}

#[pyfunction]
#[pyo3(signature = (kv_path, sidecar_path, expected_model_fp=None, expected_epoch_fp=None, expected_cvec_scale=None, max_age_s=None, now_ms=0, secret_key=None, num_threads=0))]
#[allow(clippy::too_many_arguments)]
fn py_verify_kv_full<'py>(
    py: Python<'py>,
    kv_path: &str,
    sidecar_path: &str,
    expected_model_fp: Option<&[u8]>,
    expected_epoch_fp: Option<&[u8]>,
    expected_cvec_scale: Option<f32>,
    max_age_s: Option<f64>,
    now_ms: u64,
    secret_key: Option<&[u8]>,
    num_threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mfp = parse_16(expected_model_fp, "expected_model_fp")?;
    let ep = parse_16(expected_epoch_fp, "expected_epoch_fp")?;
    let key_vec = secret_key.unwrap_or(&[]).to_vec();
    let kv_s = kv_path.to_string();
    let sc_s = sidecar_path.to_string();

    let res = py.detach(move || {
        verify_kv_full(
            Path::new(&kv_s),
            Path::new(&sc_s),
            mfp,
            ep,
            expected_cvec_scale,
            max_age_s,
            now_ms,
            &key_vec,
            num_threads,
        )
    });
    kv_result_to_pydict(py, &res)
}

#[pyfunction]
fn py_ed25519_public_key<'py>(py: Python<'py>, seed: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    if seed.len() != ED25519_SEED_BYTES {
        return Err(PyValueError::new_err(format!(
            "seed must be exactly 32 bytes, got {}",
            seed.len()
        )));
    }
    let mut arr = [0u8; ED25519_SEED_BYTES];
    arr.copy_from_slice(seed);
    Ok(PyBytes::new(py, &ed25519_public_key(&arr)))
}

#[pyfunction]
fn py_ed25519_sign<'py>(
    py: Python<'py>,
    seed: &[u8],
    message: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if seed.len() != ED25519_SEED_BYTES {
        return Err(PyValueError::new_err(format!(
            "seed must be exactly 32 bytes, got {}",
            seed.len()
        )));
    }
    let mut arr = [0u8; ED25519_SEED_BYTES];
    arr.copy_from_slice(seed);
    Ok(PyBytes::new(py, &ed25519_sign(&arr, message)))
}

#[pyfunction]
fn py_ed25519_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    ed25519_verify(public_key, message, signature)
}

#[pyfunction]
fn py_ed25519_verify_batch(
    py: Python<'_>,
    items: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>,
) -> Vec<bool> {
    py.detach(move || ed25519_verify_batch(&items))
}

#[pymodule]
fn _deadkey_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(native_caps, m)?)?;
    m.add_function(wrap_pyfunction!(py_blake2s_128, m)?)?;
    m.add_function(wrap_pyfunction!(py_slot_fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(py_merkle_root, m)?)?;
    m.add_function(wrap_pyfunction!(pack_frame_v2, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_frame_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_fuse_frame_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_correlated_fuse_frame_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_fuse_batch_v2, m)?)?;
    m.add_function(wrap_pyfunction!(py_uncertainty_to_cvec_scale, m)?)?;
    m.add_function(wrap_pyfunction!(py_hdc_sim_4096, m)?)?;
    m.add_function(wrap_pyfunction!(py_hdc_topk_crosstalk_4096, m)?)?;
    m.add_function(wrap_pyfunction!(py_seal_kv_file, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_kv_lazy, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_kv_full, m)?)?;
    m.add_function(wrap_pyfunction!(py_ed25519_public_key, m)?)?;
    m.add_function(wrap_pyfunction!(py_ed25519_sign, m)?)?;
    m.add_function(wrap_pyfunction!(py_ed25519_verify, m)?)?;
    m.add_function(wrap_pyfunction!(py_ed25519_verify_batch, m)?)?;
    Ok(())
}
