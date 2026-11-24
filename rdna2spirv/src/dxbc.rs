//! The DXBC container next to a listing's folder: input/output signatures and the mesh PSV0 (`rdna2spirv.py`).

use crate::codegen::{MsInfo, R, unsupported};
use crate::prelude::{Unsupported, root_of};

fn u32_at(d: &[u8], o: usize) -> R<u32> {
    d.get(o..o + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| Unsupported("EXC error".into()))
}

fn byte_at(d: &[u8], o: usize) -> R<u8> {
    d.get(o)
        .copied()
        .ok_or_else(|| Unsupported("EXC IndexError".into()))
}

/// `shader_container`: `<folder>/../<name>.dxbc`.
pub fn shader_container(path: &str, name: &str) -> R<Vec<u8>> {
    match std::fs::read(root_of(path).join(format!("{name}.dxbc"))) {
        Ok(d) => Ok(d),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            unsupported("no shader container (signatures, PSV0)")
        }
        Err(e) => unsupported(format!("EXC OSError {e}")),
    }
}

/// The payload of the first part tagged `tag`, as Python slices it (clipped at the end of the container).
fn part<'a>(d: &'a [u8], tag: &[u8; 4]) -> R<Option<&'a [u8]>> {
    for k in 0..u32_at(d, 28)? as usize {
        let off = u32_at(d, 32 + 4 * k)? as usize;
        if d.get(off..off + 4) == Some(&tag[..]) {
            let len = u32_at(d, off + 4)? as usize;
            let s = (off + 8).min(d.len());
            return Ok(Some(&d[s..(off + 8 + len).min(d.len())]));
        }
    }
    Ok(None)
}

/// `input_signature_full`: ISG1 elements as (system value, declared mask, read/write mask).
pub fn input_signature_full(path: &str, name: &str) -> R<Vec<(u32, u8, u8)>> {
    let d = shader_container(path, name)?;
    let Some(p) = part(&d, b"ISG1")? else {
        return Ok(vec![]);
    };
    let (cnt, eo) = (u32_at(p, 0)? as usize, u32_at(p, 4)? as usize);
    (0..cnt)
        .map(|i| {
            Ok((
                u32_at(p, eo + 32 * i + 12)?,
                byte_at(p, eo + 32 * i + 24)?,
                byte_at(p, eo + 32 * i + 25)?,
            ))
        })
        .collect()
}

/// `input_signature`: ISG1 elements as (register, mask, system value, component type).
pub fn input_signature(path: &str, name: &str) -> R<Vec<(i64, i64, i64, i64)>> {
    let d = shader_container(path, name)?;
    let Some(p) = part(&d, b"ISG1")? else {
        return Ok(vec![]);
    };
    let (cnt, eo) = (u32_at(p, 0)? as usize, u32_at(p, 4)? as usize);
    let mut out = Vec::new();
    for i in 0..cnt {
        let e = &p[(eo + 32 * i).min(p.len())..(eo + 32 * i + 32).min(p.len())];
        let w = |k: usize| u32_at(e, 4 * k).map(i64::from);
        out.push((w(5)?, i64::from(byte_at(e, 24)?), w(3)?, w(4)?));
    }
    Ok(out)
}

/// `output_signature`: OSG1 elements as (register, system value), first element per register, sorted.
pub fn output_signature(path: &str, name: &str) -> R<Vec<(i64, i64)>> {
    let d = shader_container(path, name)?;
    let Some(p) = part(&d, b"OSG1")? else {
        return Ok(vec![]);
    };
    let (cnt, eo) = (u32_at(p, 0)? as usize, u32_at(p, 4)? as usize);
    let mut seen = std::collections::BTreeMap::new();
    for i in 0..cnt {
        let e = &p[(eo + 32 * i).min(p.len())..(eo + 32 * i + 32).min(p.len())];
        let (sysv, reg) = (i64::from(u32_at(e, 12)?), i64::from(u32_at(e, 20)?));
        seen.entry(reg).or_insert(sysv);
    }
    Ok(seen.into_iter().collect())
}

/// `output_signature_full`: OSG1 elements as (register, semantic index, system value, mask, rw mask); none
/// without a container.
pub fn output_signature_full(path: &str, name: &str) -> R<Vec<(i64, i64, i64, i64, i64)>> {
    let f = root_of(path).join(format!("{name}.dxbc"));
    if !f.is_file() {
        return Ok(vec![]);
    }
    let d = std::fs::read(&f).map_err(|e| Unsupported(format!("EXC OSError {e}")))?;
    let Some(p) = part(&d, b"OSG1")? else {
        return Ok(vec![]);
    };
    let (cnt, eo) = (u32_at(p, 0)? as usize, u32_at(p, 4)? as usize);
    let mut out = Vec::new();
    for i in 0..cnt {
        let e = &p[(eo + 32 * i).min(p.len())..(eo + 32 * i + 32).min(p.len())];
        let w = |k: usize| u32_at(e, 4 * k).map(i64::from);
        out.push((
            w(5)?,
            w(2)?,
            w(3)?,
            i64::from(byte_at(e, 24)?),
            i64::from(byte_at(e, 25)?),
        ));
    }
    Ok(out)
}

/// `mesh_psv`: the PSV0 runtime info of a mesh shader, None when the part is short or not a mesh shader's.
pub fn mesh_psv(path: &str, name: &str) -> R<Option<MsInfo>> {
    let d = shader_container(path, name)?;
    let Some(p) = part(&d, b"PSV0")? else {
        return Ok(None);
    };
    let size = u32_at(p, 0)? as usize;
    let r = &p[4.min(p.len())..(4 + size).min(p.len())];
    if size < 48 || byte_at(r, 24)? != 13 {
        return Ok(None);
    }
    let h = |o: usize| -> R<i64> {
        r.get(o..o + 2)
            .map(|b| i64::from(u16::from_le_bytes([b[0], b[1]])))
            .ok_or_else(|| Unsupported("EXC error".into()))
    };
    let (maxv, maxp) = (h(12)?, h(14)?);
    let (tx, ty, tz) = (
        i64::from(u32_at(r, 36)?),
        i64::from(u32_at(r, 40)?),
        i64::from(u32_at(r, 44)?),
    );
    Ok(Some(MsInfo {
        maxv,
        maxp,
        topology: i64::from(byte_at(r, 27)?),
        threads: tx * ty * tz,
        size: (tx, ty, tz),
        shared: i64::from(u32_at(r, 0)?),
    }))
}
