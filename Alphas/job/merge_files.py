# Notebook to slim the filtered raw waveform files
import os
import glob
import pandas as pd
import sys
from tqdm import tqdm

# python merge_files.py RUN_NUMBER

# Now load in the stack 
# RUN_NUMBER = 13850
# RUN_NUMBER = 13859
# RUN_NUMBER = 14180
# RUN_NUMBER = 14498
# RUN_NUMBER = 14780
# RUN_NUMBER = 16156

RUN_NUMBER = int(sys.argv[1])

print("Combining Data Table")
directory_path = f"/media/argon/HardDrive_8TB/Krishan/NEXT100Data/alpha/filtered/{RUN_NUMBER}/"
outfile=f"files/Run_{RUN_NUMBER}_TailData.h5"

file_paths = glob.glob(os.path.join(directory_path, '*.h5'))
print(len(file_paths))

data = []

for file_path in tqdm(file_paths, desc="Loading HDF5 files", unit="file"):
    data.append(pd.read_hdf(file_path, key="data"))

data = pd.concat(data)

print(data)

# Open the HDF5 file in write mode
with pd.HDFStore(outfile, mode='w', complevel=5, complib='zlib') as store:
    store.put('data',data, format='table')