from zdc_fastmc.geometry import synthetic_geometry

def test_synthetic_hex_geometry():
    g=synthetic_geometry(); g.validate()
    degree=g.hcal_adjacency[0].sum(-1)
    assert int(degree.max())==6
    assert int(g.hcal_mask.sum())==6390
