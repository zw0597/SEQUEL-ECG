import zipfile,os,sys
z=zipfile.ZipFile(sys.argv[1]); base=sys.argv[2]; bad=0
for i in z.infolist():
    if i.is_dir(): continue
    p=os.path.join(base,i.filename)
    if not os.path.exists(p) or os.path.getsize(p)!=i.file_size:
        z.extract(i,base); bad+=1
print('refixed',bad)
