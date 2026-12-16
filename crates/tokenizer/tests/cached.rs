//! A long text encoded through the cache gives encode()'s ids, and a reasoning trimmed at its loop gives loop_start's cut,
//! the first time and from the cache. Needs Q4_MODEL.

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

#[test]
fn a_kept_loop_cut_is_the_rules() {
    let model = std::env::var("Q4_MODEL").expect("set Q4_MODEL to the GGUF");
    let tok = q4tok::Tokenizer::from_gguf(&model).unwrap();
    let sound: String = (0..300)
        .map(|i| format!("chunk {i}: lines {} to {}.\n", 200 * i, 200 * i + 200))
        .collect();
    let looped = format!(
        "{}{}",
        "Let me check the file first. ",
        "OK. Calling the tool now. I will read it. ".repeat(200)
    );
    for (text, kept) in [(sound, true), (looped, false)] {
        let ids = tok.encode_cached(&text);
        let cut = q4tok::template::loop_start(&ids, |t| tok.is_break(t));
        assert_eq!(cut == ids.len(), kept, "cut at {cut} of {}", ids.len());
        assert_eq!(tok.encode_loop_trimmed(&text), ids[..cut]);
        assert_eq!(tok.encode_loop_trimmed(&text), ids[..cut]);
    }
}
