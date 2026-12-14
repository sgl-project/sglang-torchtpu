def test_engagement_lines_logged_once(caplog):
    """Each flag logs one '[dsv41] site=... used=... rows=... width=...' line per
    traced shape: DMA used=True at an admitted width, used=False on the fallback."""
    import logging

    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    cache._LOGGED.clear()
    with caplog.at_level(logging.INFO, logger=cache.__name__):
        for width in (2048, 2048, 300):
            cache._log_site("csa2_dma_swa_blocks", width % 128 == 0, 96, width)
        cache._log_site("csa2_onehot_swa_records", True, 96, 2048)
    lines = [r.getMessage() for r in caplog.records if "site=csa2" in r.getMessage()]
    assert lines == [
        "[dsv41] site=csa2_dma_swa_blocks used=True rows=96 width=2048",
        "[dsv41] site=csa2_dma_swa_blocks used=False rows=96 width=300",
        "[dsv41] site=csa2_onehot_swa_records used=True rows=96 width=2048",
    ]


