import os
from rio_cogeo.cogeo import cog_translate
from rio_cogeo.profiles import cog_profiles

input_file = os.path.join("Rasters", "clutterHeight.tif")
cog_filename = os.path.join("Rasters", "clutterHeight_cog.tif")

# Use deflate compression (highly recommended for elevation data)
dst_profile = cog_profiles.get("deflate")

print(f"Translating {input_file} to COG...")

cog_translate(
    input_file,
    cog_filename,
    dst_profile,
    in_memory=False,
    use_cog_driver=True,
    quiet=False
)

print("Finished!")