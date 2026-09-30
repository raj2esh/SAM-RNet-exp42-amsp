p = "Train.py"
s = open(p).read()
old = "CustomSAMRNetPVT(pretrained_path='pretrained/pvt_v2_b2.pth', channels=128),"
assert s.count(old) == 1
new = "CustomSAMRNetPVT(pretrained_path='pretrained/pvt_v2_b3.pth', channels=128),"
s = s.replace(old, new)
open(p, "w").write(s)
print("fixed OK")
