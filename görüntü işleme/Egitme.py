import cv2,os
import numpy as np
from PIL import Image

#os sistem komutları için

recognizer = cv2.face.LBPHFaceRecognizer_create()
cascadePath = "face.xml"
faceCascade = cv2.CascadeClassifier(cascadePath)
path = 'yuzverileri'

def get_images_and_labels(path):
     image_paths = [os.path.join(path, f) for f in os.listdir(path)]   #klasöründen resimleri tarıyor
     images = []
     labels = []
     for image_path in image_paths:
         image_pil = Image.open(image_path).convert('L')  #resim açıp dönüştürme işlemidir
         image = np.array(image_pil, 'uint8')            #türkçe karakter kullanmamız için
         nbr = int(os.path.split(image_path)[1].split(".")[0].replace("face-", ""))  #resimlerin yeniden isimlendirilmesi burda split birleştirmedir
         print(nbr)   #resmin id numarasını bastırıyor
         faces = faceCascade.detectMultiScale(image)   #klasördeki resimleri aramamızı sağlar
         for (x, y, w, h) in faces:     #her bir resim için döngü
             images.append(image[y: y + h, x: x + w])   #resimlerin konumlarını ekliyor
             labels.append(nbr)   #labels dizisine ekleniyor
             cv2.imshow("resimler eğitiliyor...", image[y: y + h, x: x + w])  #eğitim esnasında pencere açılıp eğitimi yapar
             cv2.waitKey(10)   #bekleme süresi mili sn
     return images, labels


images, labels = get_images_and_labels(path)   #dizileri çalıştırır
cv2.imshow('test',images[0])     #pencerede test yazdırıyor. son açılan foto testtir
cv2.waitKey(1)

recognizer.train(images, np.array(labels))    #yml uzantılı dosya için eğitim yapılır
recognizer.write('training/trainerr.yml')     #yml dosyasını belirtilen adrese yazar
cv2.destroyAllWindows()
