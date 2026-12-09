//! Every case of oracle/tok/cases.jsonl (texts and llama.cpp's ids for them) must tokenize to the same ids, and the
//! ids must decode back to the text. Needs Q4_MODEL (the GGUF); with Q4_PERTURB set, one wanted id is changed and the
//! test must fail.

use serde_json::Value;

#[test]
fn same_ids_as_llama_cpp() {
    let model = std::env::var("Q4_MODEL").expect("set Q4_MODEL to the GGUF");
    let tok = q4tok::Tokenizer::from_gguf(&model).unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../oracle/tok/cases.jsonl");
    let perturb = std::env::var_os("Q4_PERTURB").is_some();
    let mut bad = 0;
    let mut n = 0;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let c: Value = serde_json::from_str(line).unwrap();
        let text = c["text"].as_str().unwrap();
        let mut want: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if perturb && n == 0 {
            want[0] += 1;
        }
        let got = tok.encode_special(text);
        n += 1;
        if got != want {
            bad += 1;
            let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!(
                "case {n}: differs at token {at}: got {:?}, want {:?}",
                &got[at..got.len().min(at + 4)],
                &want[at..want.len().min(at + 4)]
            );
        }
        assert_eq!(
            String::from_utf8_lossy(&tok.decode(&got)),
            text,
            "case {n} does not decode back"
        );
    }
    assert_eq!(bad, 0, "{bad} of {n} cases tokenize differently");
}
