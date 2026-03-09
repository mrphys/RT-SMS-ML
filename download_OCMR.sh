#Script for downloading a subset of fully sampled multi-slice 
#k-space data from the OCMR dataset (www.ocmr.info)
OUT=./ocmr_subset
mkdir -p "$OUT"
for f in \
  fs_0012_3T.h5 fs_0053_1_5T.h5 fs_0057_1_5T.h5 fs_0063_1_5T.h5 \
  fs_0069_1_5T.h5 fs_0095_1_5T.h5 fs_0045_3T.h5 fs_0056_1_5T.h5 \
  fs_0060_1_5T.h5 fs_0068_1_5T.h5 fs_0074_1_5T.h5
do
  aws s3 cp --no-sign-request "s3://ocmr/data/$f" "$OUT/$f"
done
