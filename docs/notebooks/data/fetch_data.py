from cartopy.feature import NaturalEarthFeature

if __name__ == "__main__":
    for resolution in ["10m", "50m", "110m"]:
        _ = NaturalEarthFeature("physical", "coastline", resolution).geometries()
