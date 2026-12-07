import cv2
recognizer=cv2.face.LBPHFaceRecognizer_create()   #yml uzantılı dosyayı kullanmak için çağırlır
recognizer.read('training/trainerr.yml')          #yml yi okur
cascadePath = "face.xml"    #xml yi okur
faceCascade = cv2.CascadeClassifier(cascadePath)  #face.xml dosyaını kullanılmak üzere yüklüyor
path = 'yuzverileri'

cam = cv2.VideoCapture(0)
while True:
    ret, im =cam.read()   #kamerayı okuyor
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)    #görüntüyü griye çevirir
    faces=faceCascade.detectMultiScale(gray, scaleFactor=1.5, minNeighbors=5, minSize=(100, 100), flags=cv2.CASCADE_SCALE_IMAGE)   #arama fonksiyonu
    for(x,y,w,h) in faces:
        tahminEdilenKisi, conf = recognizer.predict(gray[y:y + h, x:x + w])     #tahmin edilen kişinin konumunu bulmaya çalışır
        cv2.rectangle(im,(x,y),(x+w,y+h),(225,0,0),2)
        if(tahminEdilenKisi==2):
             tahminEdilenKisi= 'real'
        elif (tahminEdilenKisi == 11):
            tahminEdilenKisi = 'fake'
        elif (tahminEdilenKisi == 5):
            tahminEdilenKisi = 'real'
        elif (tahminEdilenKisi == 6):
            tahminEdilenKisi = 'real'
        elif (tahminEdilenKisi == 8):
            tahminEdilenKisi = 'fake'
        elif (tahminEdilenKisi == 10):
            tahminEdilenKisi = 'fake'
        else:
            tahminEdilenKisi= "Bilinmeyen kişi"
        fontFace = cv2.FONT_HERSHEY_SIMPLEX   #yazı tipi
        fontScale = 1
        fontColor = (255, 255, 255)
        cv2.putText(im, str(tahminEdilenKisi), (x, y + h), fontFace, fontScale, fontColor)   #yazdırma real fake
        cv2.imshow('im',im)    #pencere gösterme
        cv2.waitKey(10)
