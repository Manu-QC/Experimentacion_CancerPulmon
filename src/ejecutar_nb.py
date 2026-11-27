import sys, nbformat
from nbclient import NotebookClient
p = sys.argv[1]
nb = nbformat.read(p, 4)
NotebookClient(nb, timeout=3600, kernel_name="cancer_pulmon", resources={"metadata": {"path": "notebooks"}}).execute()
nbformat.write(nb, p)
print("EJECUTADO", p)
