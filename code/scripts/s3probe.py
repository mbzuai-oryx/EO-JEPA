import s3fs
s3 = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": "https://s3.bgc-jena.mpg.de:9000"})
fs = s3.ls("earthnet/earthnet2021x/val_chopped")[:2]
print("ls ok", fs)
