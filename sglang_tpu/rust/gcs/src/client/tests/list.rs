use super::*;

#[test]
fn paginated_and_full_listings_return_the_same_objects_under_the_prefix() {
    let state = Arc::new(FakeStorage::default());
    for name in ["root/a", "root/b", "other/a"] {
        state
            .objects
            .write()
            .unwrap()
            .insert(name.into(), fake_object_meta(name, 4, 1));
    }
    let client = fake_storage_client(&state);
    let first = client.list_objects_page("root/", None).unwrap();
    assert_eq!(first.objects.len(), 1);
    assert_eq!(first.objects[0], ("root/a".into(), 4, 0));
    let token = first.next_page_token.unwrap();
    let last = client.list_objects_page("root/", Some(&token)).unwrap();
    assert_eq!(last.objects.len(), 1);
    assert_eq!(last.objects[0], ("root/b".into(), 4, 0));
    assert!(last.next_page_token.is_none());

    let listed = client.list_objects("root/").unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0], first.objects[0]);
    assert_eq!(listed[1], last.objects[0]);
}

#[test]
fn listing_decodes_creation_time_in_microseconds() {
    let mut meta = Vec::new();
    put_bytes_field(1, b"x", &mut meta);
    let mut ts = Vec::new();
    put_varint_field(1, 12, &mut ts);
    put_varint_field(2, 345_000, &mut ts);
    put_bytes_field(14, &ts, &mut meta); // Object.create_time is tag 14 (12 is delete_time)
    let mut response = Vec::new();
    put_bytes_field(1, &meta, &mut response);
    let page = crate::messages::decode_list_objects_response(&response).unwrap();
    assert_eq!(page.objects, vec![("x".into(), 0, 12_000_345)]);
}
