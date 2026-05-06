import sys
print("Python:", sys.version)

try:
    import numpy as np
    print("numpy OK:", np.__version__)
except Exception as e:
    print("numpy FAIL:", e)

try:
    import scipy
    print("scipy OK:", scipy.__version__)
except Exception as e:
    print("scipy FAIL:", e)

try:
    import matplotlib
    print("matplotlib OK:", matplotlib.__version__)
except Exception as e:
    print("matplotlib FAIL:", e)

try:
    import sklearn
    print("sklearn OK:", sklearn.__version__)
except Exception as e:
    print("sklearn FAIL:", e)

try:
    import seaborn
    print("seaborn OK:", seaborn.__version__)
except Exception as e:
    print("seaborn FAIL:", e)

print("DONE")
