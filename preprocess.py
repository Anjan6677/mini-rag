from PIL import Image
import pytesseract

img = Image.open("test.png")
print("Before:", pytesseract.image_to_string(img, lang="ben+eng"))

gray = img.convert("L")
bw = gray.point(lambda x: 255 if x > 150 else 0)
bw.save("test_clean.png")
print("After:", pytesseract.image_to_string(bw, lang="ben+eng"))
