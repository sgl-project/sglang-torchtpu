use super::*;

#[test]
fn invalid_pointer_ranges_are_rejected_before_reading() {
    let client = test_client(ReadMode::Ranges(Vec::new()));
    for (ptr, size) in [(0, 1), (usize::MAX, 2)] {
        let result =
            client
                .runtime
                .block_on(client.read_with_timeout("kv", &ReadTarget::Ptr(ptr), size));
        assert!(
            result.is_err(),
            "invalid pointer range accepted: {result:?}"
        );
    }
}

#[test]
fn a_chunk_that_spans_layers_is_split_at_the_layer_boundary() {
    let client = test_client(ReadMode::PageChunks(vec![
        (0, b"a".to_vec()),
        (1, b"bcd".to_vec()),
    ]));
    let mut layers = layer_pool(b'.');
    let bases = layer_bases(&mut layers);
    let flags =
        unsafe { client.batch_read_into_pages(vec!["kv".into()], vec![2], bases, vec![2, 2], 3) };
    assert_eq!(flags, vec![true]);
    assert_eq!(&layers[0], b"....ab");
    assert_eq!(&layers[1], b"....cd");
}

#[test]
fn page_reads_with_a_bad_layout_start_no_io_and_touch_nothing() {
    let client = test_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    let keys = || vec!["a".to_string(), "b".to_string()];
    let mut layers = layer_pool(b'.');
    let bases = layer_bases(&mut layers);
    let bad = [
        // duplicate page, page outside the pool, null base, overlapping layers,
        // one page id per key missing
        (vec![0, 0], bases.clone(), 3),
        (vec![0, 3], bases.clone(), 3),
        (vec![0, 1], vec![0, bases[1]], 3),
        (vec![0, 1], vec![bases[0], bases[0] + 2], 3),
        (vec![0], bases.clone(), 3),
    ];
    for (pages, bases, blocks) in bad {
        let flags =
            unsafe { client.batch_read_into_pages(keys(), pages, bases, vec![2, 2], blocks) };
        assert_eq!(flags, vec![false, false]);
    }
    assert_eq!(layers, layer_pool(b'.'));
}

#[test]
fn grouped_reads_validate_all_pools_before_writing() {
    let client = test_client(ReadMode::PageChunks(vec![(0, b"abcd".to_vec())]));
    let mut full = layer_pool(b'.');
    let mut swa = [b'.'; 12];
    let first = (vec![1], layer_bases(&mut full), vec![2, 2], 3);
    let second = (vec![1], vec![swa.as_mut_ptr() as usize], vec![4], 3);
    let keys = || vec!["full".into(), "swa".into()];
    let rejected =
        unsafe { client.batch_read_into_page_groups(keys(), vec![first.clone(), first.clone()]) };
    assert_eq!(rejected, vec![false, false]);
    assert_eq!(full, layer_pool(b'.'));
    let flags = unsafe { client.batch_read_into_page_groups(keys(), vec![first, second]) };
    assert_eq!(flags, vec![true, true]);
    assert_eq!(&full[0], b"..ab..");
    assert_eq!(&full[1], b"..cd..");
    assert_eq!(&swa, b"....abcd....");
}

#[test]
fn a_page_with_the_wrong_object_size_is_not_valid() {
    let client = test_client(ReadMode::Page {
        size: 5,
        corrupt_crc: false,
    });
    let mut layers = layer_pool(b'.');
    let bases = layer_bases(&mut layers);
    let flags =
        unsafe { client.batch_read_into_pages(vec!["page".into()], vec![0], bases, vec![2, 2], 3) };
    assert_eq!(flags, vec![false]);
}
