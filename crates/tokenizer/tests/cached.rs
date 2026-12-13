//! A long text encoded through the cache gives encode()'s ids, the first time and from the cache. Needs Q4_MODEL.

#[test]
fn cached_ids_are_encodes() {
    let model = std::env::var("Q4_MODEL").expect("set Q4_MODEL to the GGUF");
    let tok = q4tok::Tokenizer::from_gguf(&model).unwrap();
    let text: String = (0..400)
        .map(|i| format!("line {i}: fn f{i}(x: u32) -> u32 {{ x * {i} }}\n"))
        .collect();
    let want = tok.encode(&text);
    assert_eq!(tok.encode_cached(&text), want);
    assert_eq!(tok.encode_cached(&text), want);
}
