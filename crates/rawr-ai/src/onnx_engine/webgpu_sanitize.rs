//! Zero-dependency ONNX protobuf sanitizer for WebGPU (FP16 overflow promotion,
//! `Pow(x, 2)` -> `Mul(x, x)` rewrite, and wide `Split` CPU fallback node discovery).

use half::f16;
use std::collections::HashMap;
use tracing::info;

#[derive(Clone, Copy)]
enum PbVal<'a> {
    Varint(u64),
    Fixed64(&'a [u8]),
    Bytes(&'a [u8]),
    Fixed32(&'a [u8]),
}

fn pb_read_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some(val);
        }
        shift += 7;
    }
    None
}

fn pb_write_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut b = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

fn pb_parse_fields(buf: &[u8]) -> Option<Vec<(u32, PbVal<'_>)>> {
    let mut pos = 0usize;
    let mut fields = Vec::new();
    while pos < buf.len() {
        let tag = pb_read_varint(buf, &mut pos)?;
        let field_num = (tag >> 3) as u32;
        let wire_type = tag & 7;
        let val = match wire_type {
            0 => PbVal::Varint(pb_read_varint(buf, &mut pos)?),
            1 => {
                if pos + 8 > buf.len() {
                    return None;
                }
                let slice = &buf[pos..pos + 8];
                pos += 8;
                PbVal::Fixed64(slice)
            }
            2 => {
                let len = pb_read_varint(buf, &mut pos)? as usize;
                if pos.checked_add(len)? > buf.len() {
                    return None;
                }
                let slice = &buf[pos..pos + len];
                pos += len;
                PbVal::Bytes(slice)
            }
            5 => {
                if pos + 4 > buf.len() {
                    return None;
                }
                let slice = &buf[pos..pos + 4];
                pos += 4;
                PbVal::Fixed32(slice)
            }
            _ => return None,
        };
        fields.push((field_num, val));
    }
    Some(fields)
}

fn pb_write_field(out: &mut Vec<u8>, field_num: u32, val: PbVal<'_>) {
    let wt = match val {
        PbVal::Varint(_) => 0u64,
        PbVal::Fixed64(_) => 1u64,
        PbVal::Bytes(_) => 2u64,
        PbVal::Fixed32(_) => 5u64,
    };
    pb_write_varint(out, ((field_num as u64) << 3) | wt);
    match val {
        PbVal::Varint(v) => pb_write_varint(out, v),
        PbVal::Fixed64(b) | PbVal::Fixed32(b) => out.extend_from_slice(b),
        PbVal::Bytes(b) => {
            pb_write_varint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
    }
}

/// Extracts a scalar numeric value from an ONNX `TensorProto` if it holds exactly 1 scalar element.
fn pb_tensor_scalar_f64(tensor_bytes: &[u8]) -> Option<f64> {
    const ONNX_FLOAT: u64 = 1;
    const ONNX_INT64: u64 = 7;
    const ONNX_FLOAT16: u64 = 10;
    const ONNX_DOUBLE: u64 = 11;

    let fields = pb_parse_fields(tensor_bytes)?;
    let mut data_type = 0u64;
    let mut dims_product = 1u64;
    let mut raw_data: Option<&[u8]> = None;
    let mut float_val: Option<f32> = None;
    let mut double_val: Option<f64> = None;
    let mut int32_val: Option<u64> = None;
    let mut int64_val: Option<u64> = None;

    for (fn_num, val) in fields {
        match (fn_num, val) {
            (1, PbVal::Varint(d)) => dims_product = dims_product.saturating_mul(d),
            (1, PbVal::Bytes(packed)) => {
                let mut p = 0;
                while p < packed.len() {
                    let d = pb_read_varint(packed, &mut p)?;
                    dims_product = dims_product.saturating_mul(d);
                }
            }
            (2, PbVal::Varint(dt)) => data_type = dt,
            (4, PbVal::Fixed32(b)) => {
                float_val = Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            (4, PbVal::Bytes(b)) if b.len() == 4 => {
                float_val = Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
            (5, PbVal::Varint(v)) => int32_val = Some(v),
            (5, PbVal::Bytes(packed)) => {
                let mut p = 0;
                if let Some(v) = pb_read_varint(packed, &mut p)
                    && p == packed.len()
                {
                    int32_val = Some(v);
                }
            }
            (7, PbVal::Varint(v)) => int64_val = Some(v),
            (7, PbVal::Bytes(packed)) => {
                let mut p = 0;
                if let Some(v) = pb_read_varint(packed, &mut p)
                    && p == packed.len()
                {
                    int64_val = Some(v);
                }
            }
            (9, PbVal::Bytes(b)) => raw_data = Some(b),
            (10, PbVal::Fixed64(b)) => {
                double_val = Some(f64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]));
            }
            (10, PbVal::Bytes(b)) if b.len() == 8 => {
                double_val = Some(f64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]));
            }
            _ => {}
        }
    }

    if dims_product != 1 {
        return None;
    }

    match data_type {
        ONNX_FLOAT => {
            if let Some(b) = raw_data
                && b.len() == 4
            {
                return Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64);
            }
            float_val.map(|v| v as f64)
        }
        ONNX_FLOAT16 => {
            if let Some(b) = raw_data
                && b.len() == 2
            {
                return Some(f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32() as f64);
            }
            int32_val.map(|v| f16::from_bits((v & 0xffff) as u16).to_f32() as f64)
        }
        ONNX_DOUBLE => {
            if let Some(b) = raw_data
                && b.len() == 8
            {
                return Some(f64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]));
            }
            double_val
        }
        ONNX_INT64 => {
            if let Some(b) = raw_data
                && b.len() == 8
            {
                return Some(
                    i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
                );
            }
            int64_val.map(|v| (v as i64) as f64)
        }
        _ => None,
    }
}

/// Promotes an ONNX `TensorProto` from `FLOAT16` (10) to `FLOAT` (1) if needed.
fn pb_promote_tensor_f16_to_f32(tensor_bytes: &[u8]) -> Option<Vec<u8>> {
    const ONNX_FLOAT: u64 = 1;
    const ONNX_FLOAT16: u64 = 10;

    let fields = pb_parse_fields(tensor_bytes)?;
    let is_f16 = fields
        .iter()
        .any(|(fn_num, val)| *fn_num == 2 && matches!(val, PbVal::Varint(ONNX_FLOAT16)));
    if !is_f16 {
        return None;
    }

    let mut out = Vec::with_capacity(tensor_bytes.len() * 2);
    for (fn_num, val) in fields {
        match (fn_num, val) {
            (2, PbVal::Varint(ONNX_FLOAT16)) => {
                pb_write_field(&mut out, 2, PbVal::Varint(ONNX_FLOAT));
            }
            (9, PbVal::Bytes(raw)) => {
                // Convert packed little-endian f16 raw_data -> packed little-endian f32 raw_data.
                let mut f32_buf = Vec::with_capacity(raw.len() * 2);
                for &chunk in raw.as_chunks::<2>().0 {
                    let v = f16::from_bits(u16::from_le_bytes(chunk)).to_f32();
                    f32_buf.extend_from_slice(&v.to_le_bytes());
                }
                pb_write_field(&mut out, 9, PbVal::Bytes(&f32_buf));
            }
            (5, PbVal::Varint(v)) => {
                // ONNX stores FLOAT16 elements in `int32_data` (field 5); emit `float_data` (field 4).
                let f = f16::from_bits((v & 0xffff) as u16).to_f32();
                pb_write_field(&mut out, 4, PbVal::Fixed32(&f.to_le_bytes()));
            }
            (5, PbVal::Bytes(packed)) => {
                let mut pos = 0;
                let mut f32_buf = Vec::new();
                while pos < packed.len() {
                    let v = pb_read_varint(packed, &mut pos)?;
                    let f = f16::from_bits((v & 0xffff) as u16).to_f32();
                    f32_buf.extend_from_slice(&f.to_le_bytes());
                }
                pb_write_field(&mut out, 4, PbVal::Bytes(&f32_buf));
            }
            _ => pb_write_field(&mut out, fn_num, val),
        }
    }
    Some(out)
}

/// Promotes `TypeProto.Tensor.elem_type` from `FLOAT16` (10) to `FLOAT` (1) inside a `ValueInfoProto`.
fn pb_promote_value_info_f16_to_f32(vi_bytes: &[u8]) -> Option<Vec<u8>> {
    const ONNX_FLOAT: u64 = 1;
    const ONNX_FLOAT16: u64 = 10;

    let fields = pb_parse_fields(vi_bytes)?;
    let mut changed = false;
    let mut out = Vec::with_capacity(vi_bytes.len());
    for (fn_num, val) in fields {
        if fn_num == 2
            && let PbVal::Bytes(tp_bytes) = val
            && let Some(tp_fields) = pb_parse_fields(tp_bytes)
        {
            let mut tp_out = Vec::with_capacity(tp_bytes.len());
            for (tfn, tval) in tp_fields {
                if tfn == 1
                    && let PbVal::Bytes(tt_bytes) = tval
                    && let Some(tt_fields) = pb_parse_fields(tt_bytes)
                {
                    let mut tt_out = Vec::with_capacity(tt_bytes.len());
                    for (fn_tt, val_tt) in tt_fields {
                        if fn_tt == 1 && matches!(val_tt, PbVal::Varint(ONNX_FLOAT16)) {
                            changed = true;
                            pb_write_field(&mut tt_out, 1, PbVal::Varint(ONNX_FLOAT));
                        } else {
                            pb_write_field(&mut tt_out, fn_tt, val_tt);
                        }
                    }
                    pb_write_field(&mut tp_out, 1, PbVal::Bytes(&tt_out));
                } else {
                    pb_write_field(&mut tp_out, tfn, tval);
                }
            }
            pb_write_field(&mut out, 2, PbVal::Bytes(&tp_out));
        } else {
            pb_write_field(&mut out, fn_num, val);
        }
    }
    changed.then_some(out)
}

/// Sanitizes an ONNX model protobuf in memory for ONNX Runtime WebGPU (Dawn/Metal & Vulkan):
/// - Replaces `Pow(x, 2.0)` nodes with `Mul(x, x)` to eliminate WebGPU `Pow` fusion breaks (3-4x speedup).
/// - Promotes `FLOAT16` graphs containing spatial reduction/normalization ops (`ReduceMean`,
///   `GlobalAveragePool`, `LayerNormalization`, `InstanceNormalization`, `GroupNormalization`)
///   to `FLOAT32` to prevent WebGPU f16 accumulator overflow (`> 65504.0 -> NaN -> 0.0`).
///
/// Returns `None` if no transformation is needed.
pub(crate) fn sanitize_onnx_for_webgpu(model_bytes: &[u8]) -> Option<Vec<u8>> {
    const ONNX_FLOAT: u64 = 1;
    const ONNX_FLOAT16: u64 = 10;

    let model_fields = pb_parse_fields(model_bytes)?;
    let graph_bytes = model_fields.iter().find_map(|(fn_num, val)| {
        if *fn_num == 7
            && let PbVal::Bytes(b) = val
        {
            Some(*b)
        } else {
            None
        }
    })?;

    let graph_fields = pb_parse_fields(graph_bytes)?;

    // Pass 1: collect scalar constants == 2.0, check for FP16 tensors, reduction ops, and Pow(x, 2).
    let mut const_two_names: HashMap<&[u8], ()> = HashMap::new();
    let mut has_f16 = false;
    let mut has_reduction_op = false;
    let mut has_pow_node = false;

    for &(gfn, gval) in &graph_fields {
        match (gfn, gval) {
            (5, PbVal::Bytes(t_bytes)) => {
                // GraphProto.initializer (TensorProto)
                if let Some(tf) = pb_parse_fields(t_bytes) {
                    let mut name: Option<&[u8]> = None;
                    for (fn_t, vt) in tf {
                        if fn_t == 2 && matches!(vt, PbVal::Varint(ONNX_FLOAT16)) {
                            has_f16 = true;
                        } else if fn_t == 8
                            && let PbVal::Bytes(nm) = vt
                        {
                            name = Some(nm);
                        }
                    }
                    if let Some(nm) = name
                        && let Some(s) = pb_tensor_scalar_f64(t_bytes)
                        && (s - 2.0).abs() < 1e-6
                    {
                        const_two_names.insert(nm, ());
                    }
                }
            }
            (1, PbVal::Bytes(n_bytes)) => {
                // GraphProto.node (NodeProto)
                if let Some(nf) = pb_parse_fields(n_bytes) {
                    let mut op_type: &[u8] = b"";
                    let mut first_out: Option<&[u8]> = None;
                    for &(fn_n, vn) in &nf {
                        if fn_n == 4
                            && let PbVal::Bytes(op) = vn
                        {
                            op_type = op;
                        } else if fn_n == 2
                            && first_out.is_none()
                            && let PbVal::Bytes(o) = vn
                        {
                            first_out = Some(o);
                        }
                    }
                    if matches!(
                        op_type,
                        b"ReduceMean"
                            | b"GlobalAveragePool"
                            | b"LayerNormalization"
                            | b"InstanceNormalization"
                            | b"GroupNormalization"
                    ) {
                        has_reduction_op = true;
                    } else if op_type == b"Pow" {
                        has_pow_node = true;
                    } else if op_type == b"Constant"
                        && let Some(out_name) = first_out
                    {
                        for &(fn_n, vn) in &nf {
                            if fn_n == 5
                                && let PbVal::Bytes(a_bytes) = vn
                                && let Some(af) = pb_parse_fields(a_bytes)
                            {
                                for (fn_a, va) in af {
                                    if fn_a == 5
                                        && let PbVal::Bytes(t_bytes) = va
                                        && let Some(s) = pb_tensor_scalar_f64(t_bytes)
                                        && (s - 2.0).abs() < 1e-6
                                    {
                                        const_two_names.insert(out_name, ());
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (11 | 12, PbVal::Bytes(vi_bytes))
                if !has_f16 && pb_promote_value_info_f16_to_f32(vi_bytes).is_some() =>
            {
                has_f16 = true;
            }
            _ => {}
        }
    }

    let promote_fp16 = has_f16 && has_reduction_op;
    let check_pow2 = has_pow_node && !const_two_names.is_empty();
    if !promote_fp16 && !check_pow2 {
        return None;
    }

    // Pass 2: rebuild GraphProto with requested rewrites.
    let mut pow_rewritten = 0usize;
    let mut new_graph = Vec::with_capacity(if promote_fp16 {
        graph_bytes.len() * 2
    } else {
        graph_bytes.len()
    });

    for &(gfn, gval) in &graph_fields {
        match (gfn, gval) {
            (1, PbVal::Bytes(n_bytes)) => {
                let nf = pb_parse_fields(n_bytes)?;
                let mut op_type: &[u8] = b"";
                let mut inputs: Vec<&[u8]> = Vec::new();
                for &(fn_n, vn) in &nf {
                    if fn_n == 4
                        && let PbVal::Bytes(op) = vn
                    {
                        op_type = op;
                    } else if fn_n == 1
                        && let PbVal::Bytes(inp) = vn
                    {
                        inputs.push(inp);
                    }
                }

                let rewrite_this_pow = check_pow2
                    && op_type == b"Pow"
                    && inputs.len() == 2
                    && const_two_names.contains_key(inputs[1]);

                if !rewrite_this_pow && !promote_fp16 {
                    pb_write_field(&mut new_graph, 1, PbVal::Bytes(n_bytes));
                    continue;
                }

                let mut node_out = Vec::with_capacity(n_bytes.len());
                if rewrite_this_pow {
                    pow_rewritten += 1;
                }
                for (fn_n, vn) in nf {
                    if rewrite_this_pow && fn_n == 4 {
                        pb_write_field(&mut node_out, 4, PbVal::Bytes(b"Mul"));
                    } else if rewrite_this_pow && fn_n == 1 {
                        // Emit both inputs as `inputs[0]` so `Pow(x, 2)` becomes `Mul(x, x)`.
                        pb_write_field(&mut node_out, 1, PbVal::Bytes(inputs[0]));
                    } else if promote_fp16
                        && fn_n == 5
                        && let PbVal::Bytes(a_bytes) = vn
                        && let Some(af) = pb_parse_fields(a_bytes)
                    {
                        let attr_name = af.iter().find_map(|(fa, va)| {
                            if *fa == 1
                                && let PbVal::Bytes(nm) = va
                            {
                                Some(*nm)
                            } else {
                                None
                            }
                        });
                        let mut attr_out = Vec::with_capacity(a_bytes.len());
                        for (fa, va) in af {
                            if (fa == 5 || fa == 10)
                                && let PbVal::Bytes(t_bytes) = va
                            {
                                if let Some(promoted) = pb_promote_tensor_f16_to_f32(t_bytes) {
                                    pb_write_field(&mut attr_out, fa, PbVal::Bytes(&promoted));
                                } else {
                                    pb_write_field(&mut attr_out, fa, PbVal::Bytes(t_bytes));
                                }
                            } else if op_type == b"Cast"
                                && attr_name == Some(b"to".as_slice())
                                && fa == 3
                                && matches!(va, PbVal::Varint(ONNX_FLOAT16))
                            {
                                pb_write_field(&mut attr_out, 3, PbVal::Varint(ONNX_FLOAT));
                            } else {
                                pb_write_field(&mut attr_out, fa, va);
                            }
                        }
                        pb_write_field(&mut node_out, 5, PbVal::Bytes(&attr_out));
                    } else {
                        pb_write_field(&mut node_out, fn_n, vn);
                    }
                }
                pb_write_field(&mut new_graph, 1, PbVal::Bytes(&node_out));
            }
            (5, PbVal::Bytes(t_bytes)) if promote_fp16 => {
                if let Some(promoted) = pb_promote_tensor_f16_to_f32(t_bytes) {
                    pb_write_field(&mut new_graph, 5, PbVal::Bytes(&promoted));
                } else {
                    pb_write_field(&mut new_graph, 5, PbVal::Bytes(t_bytes));
                }
            }
            (11..=13, PbVal::Bytes(vi_bytes)) if promote_fp16 => {
                if let Some(promoted) = pb_promote_value_info_f16_to_f32(vi_bytes) {
                    pb_write_field(&mut new_graph, gfn, PbVal::Bytes(&promoted));
                } else {
                    pb_write_field(&mut new_graph, gfn, PbVal::Bytes(vi_bytes));
                }
            }
            _ => pb_write_field(&mut new_graph, gfn, gval),
        }
    }

    if !promote_fp16 && pow_rewritten == 0 {
        return None;
    }

    info!(
        "Sanitized ONNX graph for WebGPU (promote_fp16_to_fp32={promote_fp16}, pow2_to_mul={pow_rewritten})"
    );

    let mut new_model = Vec::with_capacity(new_graph.len() + 256);
    for (fn_m, vm) in model_fields {
        if fn_m == 7 {
            pb_write_field(&mut new_model, 7, PbVal::Bytes(&new_graph));
        } else {
            pb_write_field(&mut new_model, fn_m, vm);
        }
    }
    Some(new_model)
}

/// Collects node names in an ONNX graph whose WebGPU shader would exceed WebGPU's
/// `maxStorageBuffersPerShaderStage` limit (guaranteed minimum 8, Dawn Metal default 10).
///
/// Specifically, ONNX Runtime's WebGPU `Split` kernel binds `1 input + N outputs` storage
/// buffers in a single dispatch without chunking (unlike `Concat`, which chunks internally),
/// causing models like BiRefNet-Lite (16-way and 32-way decoder `Split` ops) to fail at
/// runtime unless those nodes are routed to CPU via `forceCpuNodeNames`.
pub(crate) fn collect_webgpu_force_cpu_nodes(model_bytes: &[u8]) -> Vec<String> {
    let mut names = Vec::new();
    let Some(model_fields) = pb_parse_fields(model_bytes) else {
        return names;
    };
    let Some(graph_bytes) = model_fields.iter().find_map(|(fn_num, val)| {
        if *fn_num == 7
            && let PbVal::Bytes(b) = val
        {
            Some(*b)
        } else {
            None
        }
    }) else {
        return names;
    };
    let Some(graph_fields) = pb_parse_fields(graph_bytes) else {
        return names;
    };

    for &(gfn, gval) in &graph_fields {
        if gfn != 1 {
            continue;
        }
        let PbVal::Bytes(n_bytes) = gval else {
            continue;
        };
        let Some(nf) = pb_parse_fields(n_bytes) else {
            continue;
        };
        let mut op_type: &[u8] = b"";
        let mut node_name: &[u8] = b"";
        let mut num_outputs = 0usize;
        for (fn_n, vn) in nf {
            match (fn_n, vn) {
                (4, PbVal::Bytes(op)) => op_type = op,
                (3, PbVal::Bytes(nm)) => node_name = nm,
                (2, PbVal::Bytes(_)) => num_outputs += 1,
                _ => {}
            }
        }
        // 1 data input + num_outputs > 8 storage buffers (WebGPU spec minimum).
        if op_type == b"Split" && num_outputs > 7 && !node_name.is_empty() {
            names.push(String::from_utf8_lossy(node_name).into_owned());
        }
    }
    names
}
