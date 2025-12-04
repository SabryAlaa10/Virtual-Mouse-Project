# ==============================================================================
# Virtual Mouse - الماوس الافتراضي
# التحكم في الماوس باستخدام حركة اليد والإيماءات
# ==============================================================================

# ================== Import Libraries ==================
import cv2
import time
import numpy as np
import autopy
import HandTrackingModule as htm

# ================== Configuration ==================
# إعدادات الكاميرا
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_ID = 0

# إعدادات منطقة الحركة
FRAME_REDUCTION = 100  # تقليل منطقة الحركة من الحواف

# إعدادات حركة الماوس
SMOOTHENING = 5  # كلما قل الرقم زادت سرعة الاستجابة (3-10)
CLICK_DISTANCE = 35  # المسافة المطلوبة للنقر (بالبكسل)
CLICK_DELAY = 0.3  # تأخير بين النقرات (بالثانية) لمنع النقر المتكرر

# ================== Initialize Camera ==================
cap = cv2.VideoCapture(CAM_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)  # تحديد FPS للكاميرا

# ================== Initialize Hand Detector ==================
detector = htm.handDetector(maxHands=1, detectionCon=0.7, trackCon=0.7)

# ================== Initialize Variables ==================
pTime = 0  # للتحكم في FPS
pLocX, pLocY = 0, 0  # الموقع السابق للماوس
cLocX, cLocY = 0, 0  # الموقع الحالي للماوس
lastClickTime = 0  # وقت آخر نقرة

# الحصول على حجم الشاشة
wScr, hScr = autopy.screen.size()

# ================== Helper Functions ==================
def move_mouse(x1, y1, pLocX, pLocY):
    """تحريك الماوس مع Smoothing"""
    # تحويل الإحداثيات من الكاميرا للشاشة
    x3 = np.interp(x1, (FRAME_REDUCTION, CAM_WIDTH - FRAME_REDUCTION), (0, wScr))
    y3 = np.interp(y1, (FRAME_REDUCTION, CAM_HEIGHT - FRAME_REDUCTION), (0, hScr))
    
    # Smoothing للحركة السلسة (Exponential Moving Average)
    cLocX = pLocX + (x3 - pLocX) / SMOOTHENING
    cLocY = pLocY + (y3 - pLocY) / SMOOTHENING
    
    # التأكد من أن الإحداثيات داخل حدود الشاشة
    moveX = max(0, min(wScr - 1, wScr - cLocX))
    moveY = max(0, min(hScr - 1, cLocY))
    
    # تحريك الماوس
    autopy.mouse.move(moveX, moveY)
    
    return cLocX, cLocY

def can_click():
    """التحقق من إمكانية النقر (لمنع النقر المتكرر)"""
    global lastClickTime
    currentTime = time.time()
    if currentTime - lastClickTime > CLICK_DELAY:
        lastClickTime = currentTime
        return True
    return False

# ================== Main Loop ==================
while True:
    # 1. قراءة وتجهيز الصورة
    success, img = cap.read()
    if not success:
        continue
    img = cv2.flip(img, 1)  # عكس الصورة أفقياً (مثل المرآة)
    
    # 2. الكشف عن اليد وإيجاد المواقع
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img, draw=False)
    
    # 3. رسم منطقة الحركة
    cv2.rectangle(img, (FRAME_REDUCTION, FRAME_REDUCTION), 
                  (CAM_WIDTH - FRAME_REDUCTION, CAM_HEIGHT - FRAME_REDUCTION), 
                  (255, 0, 255), 2)
    
    # 4. معالجة اليد إذا تم الكشف عنها
    if len(lmList) != 0:
        # إحداثيات الأصابع المهمة
        x1, y1 = lmList[8][1:]   # طرف السبابة
        x2, y2 = lmList[12][1:]  # طرف الوسطى
        
        # معرفة الأصابع المرفوعة
        fingers = detector.fingersUp()
        
        # ─────────────────────────────────────────────────────────
        # وضع الحركة: السبابة فقط مرفوعة ☝️
        # ─────────────────────────────────────────────────────────
        if fingers[1] == 1 and fingers[2] == 0:
            # تحريك الماوس
            pLocX, pLocY = move_mouse(x1, y1, pLocX, pLocY)
            
            # رسم مؤشر على السبابة
            cv2.circle(img, (x1, y1), 12, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), 18, (255, 0, 255), 2)
            cv2.putText(img, "MOVE", (x1 - 25, y1 - 25), 
                       cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 255), 2)
        
        # ─────────────────────────────────────────────────────────
        # وضع النقر: السبابة والوسطى مرفوعتين ✌️
        # ─────────────────────────────────────────────────────────
        elif fingers[1] == 1 and fingers[2] == 1:
            # حساب المسافة بين السبابة والوسطى
            length, img, lineInfo = detector.findDistance(8, 12, img)
            cx, cy = lineInfo[4], lineInfo[5]  # نقطة المنتصف
            
            # رسم مؤشر النقر
            if length < CLICK_DISTANCE:
                cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)
                cv2.putText(img, "CLICK!", (cx - 30, cy - 25), 
                           cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 2)
                
                # تنفيذ النقر مع التحقق من التأخير
                if can_click():
                    autopy.mouse.click()
            else:
                cv2.circle(img, (cx, cy), 15, (255, 255, 0), 2)
                cv2.putText(img, "READY", (cx - 30, cy - 25), 
                           cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 0), 2)
    
    # 5. عرض معلومات على الشاشة
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    
    # عرض FPS
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), 
               cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
    
    # عرض التعليمات
    cv2.putText(img, "Index finger: Move | Index+Middle: Click", (20, CAM_HEIGHT - 20), 
               cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)
    
    # 6. عرض الصورة
    cv2.imshow("Virtual Mouse", img)
    
    # 7. شرط الخروج
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================== Cleanup ==================
cap.release()
cv2.destroyAllWindows()
