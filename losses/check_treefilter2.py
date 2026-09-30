import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'kernels/lib_tree_filter')
try:
    from kernels.lib_tree_filter.modules.tree_filter import MinimumSpanningTree, TreeFilter2D
    print('IMPORT_OK')
    import torch
    mst = MinimumSpanningTree(TreeFilter2D.norm2_distance).cuda()
    tf = TreeFilter2D(groups=1, sigma=0.002).cuda()
    x = torch.randn(1, 3, 16, 16).cuda()
    feat = torch.randn(1, 8, 16, 16).cuda()
    tree = mst(x)
    out = tf(feature_in=feat, embed_in=x, tree=tree)
    print('FORWARD_OK, output shape:', tuple(out.shape))
except Exception as e:
    import traceback
    traceback.print_exc()
    print('FAILED:', repr(e))
