//! Directory listing and create-only writes.

use super::*;

#[test]
fn list_dirs_returns_immediate_subdirectories_of_the_prefix() {
    let state = Arc::new(FakeStorage::default());
    for name in [
        "root/2026120510/s/a.bin",
        "root/2026120510/s/b.bin",
        "root/2026120511/s/a.bin",
        "root/_reaper/slot",
        "other/2026120510/s/a.bin",
    ] {
        state
            .objects
            .write()
            .unwrap()
            .insert(name.into(), fake_object_meta(name, 4, 1));
    }
    let client = fake_storage_client(&state);
    let dirs = client
        .runtime
        .block_on(client.list_dirs_async("root/"))
        .unwrap();
    assert_eq!(
        dirs,
        ["root/2026120510/", "root/2026120511/", "root/_reaper/"].map(String::from)
    );
}

#[test]
fn create_only_write_spec_sets_generation_match_zero() {
    let metadata = BTreeMap::new();
    let spec = |create_only| FirstWriteSpec {
        bucket: "b",
        object: "o",
        metadata: &metadata,
        appendable: false,
        create_only,
    };
    let write_spec = |create_only| {
        let (msg, _) =
            encode_bidi_write_request(Some(spec(create_only)), 0, &[], true, true, true, Some(0));
        proto_bytes(&msg, 2)
    };
    assert_eq!(optional_proto_int(&write_spec(true), 3), Some(0));
    assert_eq!(optional_proto_int(&write_spec(false), 3), None);
}
