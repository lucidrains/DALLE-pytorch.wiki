I can't guarantee that these links will stay up - but for now please chime in and let me know if they aren't working for you. I may need to set them as public again.

This is a list of datasets which I have downloaded - downsized to 256px and had their captions placed in a .txt file next to their respective 
 image (as per the default DataLoader in `train_dalle.py`. Please check the specifics of each one though - in particular WIT doesn't have captions yet but has a filename which contains the article title.


I'll start with my favorite one (although perhaps the least useful one in this case):
## OpenAI's DALL-E Blog Post CDN Images (~1.1 million image-text pairs) https://openai.com/blog/dall-e/

This dataset was really fun to collect. I understand it's a bunch of generations made with dall-e and it has problems with lack of diversity, but it took essentially all the tools I've learned so far to put it together. Digging through their blog post, inspecting the network traffic - finding the obscured/minified JavaScript they were using to pull up those images - and then finally realizing - woah, there's 1.1 million of these things. Then back to my linux environment for some ImageMagick and archiving, and finally I figured out how to run, train, and inspect the results with my more recent pytorch skills. 

I'm sure this was dumb and they released it more officially to people in the know, or whatever. They obviously have decent permissions configured on their setup and I imagine this made it easier to share results for peer review. _anyway_ lemme know if you use it. I think something like the CUB result on the mannequins alone in this set (1/32 of the whole dataset) would generalize really well with the parameters from the CUB result. 

images: `wget https://www.dropbox.com/s/a4jx0pe6oc1e5r7/openai_dalle_gen.tar.gz`

captions: `wget https://www.dropbox.com/s/p2axzlxslh0z07z/blog_captions.tar.gz`


## **(en) 'WIT 380K Small' (~380k images/~24GiB)**
380k Wikepedia Image Text images resized to 256 px and jpeg compressed at 95% with mogrify. Just the english captions unfortunately. We had plans to introduce translation from other languages but they were scrapped after the announcement of larger existing efforts. 

```bash
wget https://www.dropbox.com/s/qrufasneaduttmc/wit_en_small_380k.tar.gz;
mkdir wit;
tar -xf wit_en_small_380k.tar.gz --directory=wit;
```

**No captions yet,** although the filename is very frequently the "article title". You could just replace underscores with spaces and remove the extension in a slightly modified DataLoader.


## **Virtual Genome 256px(~100k images)**
```
wget https://www.dropbox.com/s/k318w1jgotoor5h/virtual_genome_images_256px.tar.gz;
mkdir virtual_genome;
tar -xf virtual_genome_images_256px.tar.gz --directory=virtual_genome
```
### **Virtual Genome *Region Descriptions* (~100K captions)**

Place this in the same folder as your images if you want to use the default DataLoader with this dataset.
```
wget https://www.dropbox.com/s/30sdd7f9m2nuii2/virtual_genome_captions.tar.gz
tar -xf virtual_genome_captions.tar.gz --directory=virtual_genome
```


## OpenImagesV6 with "Localized Annotations" (504,416 images)
This is a pretty clean dataset and works decently in my efforts. We need more, but you'll be able to see it generalize to a (very limited) degree after a full epoch.

Some of the captions will exceed the token length of 256. You will need to trim these or throw them out in your DataLoader.

images: `wget https://www.dropbox.com/s/dpqqewh7kum36vp/open_images_256.tar.gz`

captions: `wget https://www.dropbox.com/s/o33hxj3azn185sw/open_images_v6_captions_1.tar.gz`


## COCO 2017 (~200,000 images) 
This one was all @awilson - https://github.com/lucidrains/DALLE-pytorch/issues/80#issuecomment-799898611

Training set downscaled to 256px. Captions in the folder.

`wget https://www.dropbox.com/s/dtjjz9cpenmpowr/train2017.zip`



