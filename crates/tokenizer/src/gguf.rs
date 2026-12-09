//! The metadata of a GGUF file (v3): what the tokenizer needs, read without the tensors.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

struct Reader<R: Read>(R);

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> std::io::Result<String> {
        let n = self.u64()? as usize;
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
    fn value(&mut self, t: u32) -> std::io::Result<Value> {
        Ok(match t {
            0 => Value::Int(i8::from_le_bytes(self.bytes()?) as i64),
            1 => Value::Int(u8::from_le_bytes(self.bytes()?) as i64),
            2 => Value::Int(i16::from_le_bytes(self.bytes()?) as i64),
            3 => Value::Int(u16::from_le_bytes(self.bytes()?) as i64),
            4 => Value::Int(i32::from_le_bytes(self.bytes()?) as i64),
            5 => Value::Int(u32::from_le_bytes(self.bytes()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?) as f64),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Array(v)
            }
            10 => Value::Int(u64::from_le_bytes(self.bytes()?) as i64),
            11 => Value::Int(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown GGUF value type",
                ))
            }
        })
    }
}

/// The key-value metadata of a GGUF file.
pub fn metadata(path: &str) -> std::io::Result<HashMap<String, Value>> {
    let mut r = Reader(BufReader::new(File::open(path)?));
    if &r.bytes::<4>()? != b"GGUF" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a GGUF file"));
    }
    let version = r.u32()?;
    if version < 2 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGUF version 1 is not read",
        ));
    }
    let _tensors = r.u64()?;
    let n = r.u64()?;
    let mut kv = HashMap::new();
    for _ in 0..n {
        let k = r.string()?;
        let t = r.u32()?;
        kv.insert(k, r.value(t)?);
    }
    Ok(kv)
}
