import mirdata

def download_saraga_carnatic(data_home: str = "data/raw/saraga_carnatic"):
    dataset = mirdata.initialize("saraga_carnatic", data_home=data_home)
    dataset.download()
    dataset.validate()
    print(f"Downloaded {len(dataset.track_ids)} tracks")
    return dataset

if __name__ == "__main__":
    download_saraga_carnatic()