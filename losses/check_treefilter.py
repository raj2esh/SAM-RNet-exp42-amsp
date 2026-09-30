import sys
sys.path.insert(0, '.')
try:
    from kernels.lib_tree_filter.modules.tree_filter import MinimumSpanningTree
    print('IMPORT_OK')
except Exception as e:
    print('IMPORT_FAILED:', repr(e))
