import cv2
import numpy as np

wbc_circles = []

def detect_akyuvar_cells(color, text):
    global wbc_circles
    wbc_circles = []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 11)

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)


    contours = sorted(contours,key= lambda x:(cv2.boundingRect(x)[1]//100,  cv2.boundingRect(x)[0]))
    akyuvar_sayi = 0 

    for cnt in (contours):

        area = cv2.contourArea(cnt)
        if area < 1000:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        cx, cy, radius = int(cx), int(cy), int(radius)
        wbc_circles.append((cx, cy, radius))

        cv2.circle(result, (cx, cy), radius+8, color, 2)
        cv2.putText(result, text, (cx - 30, cy - radius - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        
        akyuvar_sayi = akyuvar_sayi+1

        cv2.putText(result,str(akyuvar_sayi),(cx,cy),cv2.FONT_HERSHEY_SIMPLEX,0.6, (255, 255, 100), 2, cv2.LINE_AA)



def detect_alyuvar_cells(color, text):
    global wbc_circles

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)

    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.0, minDist=14, param1=50, param2=21, minRadius=8, maxRadius=40)

    if circles is None:
        return

    circles = np.round(circles[0, :]).astype(int)
    circles = sorted(circles,key= lambda c:(c[1]//25, c[0]))

    alyuvar_sayi = 0 
    
    for (cx, cy, radius) in circles:

        # Skip if overlapping a WBC
        too_close = False
        for (wx, wy, wr) in wbc_circles:
            dist = np.sqrt((cx - wx)**2 + (cy - wy)**2)
            if dist < wr + radius * 0.5:
                too_close = True
                break
        if too_close:
            continue

        # Skip dark/saturated centers (WBC-like pixels)
        roi = img[max(0, cy-8):cy+8, max(0, cx-8):cx+8]
        if roi.size == 0:
            continue
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        if np.mean(hsv_roi[:, :, 1]) > 130 or np.mean(hsv_roi[:, :, 2]) < 90:
            continue

        alyuvar_sayi = alyuvar_sayi +1 

        cv2.putText(result,str(alyuvar_sayi), (cx-5,cy),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,255),1,cv2.LINE_AA)
        cv2.circle(result, (cx, cy), radius, color, 2)
        cv2.putText(result, text, (cx - 25, cy - radius - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        


        


img = cv2.imread("cells.png")
result = img.copy()

detect_akyuvar_cells((255, 0, 0), "Akyuvar")
detect_alyuvar_cells((0, 255, 0), "Alyuvar")

cv2.imshow("Original", img)
cv2.imshow("Results", result)
cv2.waitKey(0)
cv2.destroyAllWindows()