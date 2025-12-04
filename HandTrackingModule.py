import cv2 
import mediapipe as mp
import time
import math
import numpy as np


class handDetector():
    def __init__(self , mode = False , maxHands = 2 , detectionCon = 0.5 , trackCon = 0.5):
        self.mode = mode # False = فيديو، True = صورة
        self.maxHands = maxHands # عدد الأيدي المراد تتبعها (افتراضي 2)
        self.detectionCon = detectionCon # دقة الكشف (0.5 = 50%)
        self.trackCon = trackCon # دقة التتبع (0.5 = 50%)

        self.mpHands = mp.solutions.hands  # الوصول لحل الأيدي من MediaPipe
        self.hands = self.mpHands.Hands(static_image_mode=self.mode, 
                                        max_num_hands=self.maxHands,
                                        min_detection_confidence=self.detectionCon, 
                                        min_tracking_confidence=self.trackCon) # تهيئة نموذج الأيدي
        self.mpDraw = mp.solutions.drawing_utils
        self.tipIds = [4, 8, 12, 16, 20] # أرقام أطراف الأصابع 4 = طرف الإبهام , 8 = طرف السبابة , 12 = طرف الوسطى , 16 = طرف البنصر , 20 = طرف الخنصر

    def findHands(self , img , draw = True):
        imgRGB = cv2.cvtColor(img , cv2.COLOR_BGR2RGB) # تحويل الصورة من BGR إلى RGB
        self.results = self.hands.process(imgRGB) # معالجة الصورة للكشف عن الأيدي

        if self.results.multi_hand_landmarks: # إذا تم الكشف عن أيدي
            for handLms in self.results.multi_hand_landmarks: # التكرار عبر كل يد مكتشفة
                if draw:
                    self.mpDraw.draw_landmarks(img , handLms ,
                                               self.mpHands.HAND_CONNECTIONS) # رسم المعالم على الصورة
        return img
    
    def findPosition(self , img , handNo = 0 , draw = True):
        xlist = []
        ylist = []
        bbox = []
        self.lmList = [] # قائمة النقاط النهائية

        if self.results.multi_hand_landmarks: # إذا تم الكشف عن أيدي
            myHand = self.results.multi_hand_landmarks[handNo] # الأيدي المراد تتبعها

            for id , lm in enumerate(myHand.landmark): # 21 معلم في الأيدي، التكرار عبر كل معلم في اليد
                h , w , c = img.shape # ارتفاع وعرض القناة للصورة
                cx , cy = int(lm.x * w) , int(lm.y * h) # تحويل الإحداثيات النسبية إلى إحداثيات بكسل
                xlist.append(cx)
                ylist.append(cy)
                self.lmList.append([id , cx , cy]) # إضافة المعلم إلى القائمة النهائية

                if draw:
                    cv2.circle(img , (cx , cy) , 5 , (255 , 0 , 0) , cv2.FILLED) # رسم دائرة على المعلم
                
            xmin , xmax = min(xlist) , max(xlist)
            ymin , ymax = min(ylist) , max(ylist)
            bbox = xmin , ymin , xmax , ymax

            if draw:
                cv2.rectangle(img , (xmin - 20 , ymin - 20) , (xmax + 20 , ymax + 20) , (0 , 255 , 0) , 2) # رسم مستطيل على الصورة

        return self.lmList , bbox
    
    def fingersUp(self):
        fingers = [] # قائمة الأصابع المراد تتبعها
        # التكرار عبر كل صفة في قائمة الأيدي
        if self.lmList[self.tipIds[0]][1] > self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1) # الإبهام مفتوح
        else:
            fingers.append(0) # الإبهام مغلق

        for id in range(1 , 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1) # الإصبع مفتوح
            else:
                fingers.append(0) # الإصبع مغلق
        return fingers
    
    def findDistance(self , p1 , p2 , img , draw = True , r = 15 , t = 3):
        x1 , y1 = self.lmList[p1][1] , self.lmList[p1][2]
        x2 , y2 = self.lmList[p2][1] , self.lmList[p2][2]
        cx , cy = (x1 + x2) // 2 , (y1 + y2) // 2

        if draw:
            cv2.line(img , (x1 , y1) , (x2 , y2) , (255 , 0 , 255) , t)
            cv2.circle(img , (x1 , y1) , r , (255 , 0 , 255) , cv2.FILLED)
            cv2.circle(img , (x2 , y2) , r , (255 , 0 , 255) , cv2.FILLED)
            cv2.circle(img , (cx , cy) , r , (0 , 0 , 255) , cv2.FILLED)

        length = math.hypot(x2 - x1 , y2 - y1)

        return length , img , [x1 , y1 , x2 , y2 , cx , cy]

    def main():
        pTime = 0
        cap = cv2.VideoCapture(1)
        detector = handDetector()
    
        while True:
            success, img = cap.read()
            img = detector.findHands(img)
            lmList, bbox = detector.findPosition(img)  # ⚠️ استقبال bbox أيضاً
            
            if len(lmList) != 0:
                print(lmList[4])
            
            cTime = time.time()
            fps = 1 / (cTime - pTime)
            pTime = cTime
            
            cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3,
            (255, 0, 255), 3)
            
            cv2.imshow("Image", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):  # اضغط Q للخروج
                break
    
        cap.release()
        cv2.destroyAllWindows()