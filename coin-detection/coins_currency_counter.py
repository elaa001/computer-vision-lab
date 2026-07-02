import cv2
import numpy as np

def nothing(x):
    pass

# 1. Load the target image 
img_orig = cv2.imread("turk.png") 
img_orig = cv2.resize(img_orig, (450, 400))
gray_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)

# 2. Setup Master Control Window (Made slightly taller for the currency switcher)
cv2.namedWindow("Control Panel", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Control Panel", 460, 580)

# --- NEW: Currency Switcher Trackbar (0: TRY, 1: USD, 2: EUR) ---
cv2.createTrackbar("Currency Mode", "Control Panel", 0, 2, nothing)


# --- Segmentation Sliders ---
cv2.createTrackbar("Median Blur", "Control Panel", 7, 31, nothing)
cv2.createTrackbar("Closing Size", "Control Panel", 2, 60, nothing)
cv2.createTrackbar("Dilate Size", "Control Panel", 7, 30, nothing)
cv2.createTrackbar("Foreground %", "Control Panel", 49, 95, nothing)     
cv2.createTrackbar("Invert Background", "Control Panel", 0, 1, nothing)  

# --- Structural Radius Sliders ---
# Think of these as Tier 1 (Smallest) to Tier 6 (Largest)
cv2.createTrackbar("Min_Alan", "Control Panel", 1000, 10000, nothing)
cv2.createTrackbar("R_Tier 6 (Max)", "Control Panel", 0, 120, nothing)   # 5 TL / $1  / 2€
cv2.createTrackbar("R_Tier 5", "Control Panel", 32, 120, nothing)         # 1 TL / 50¢ / 1€
cv2.createTrackbar("R_Tier 4", "Control Panel", 30, 120, nothing)         # 50 Kr/ 25¢ / 50c
cv2.createTrackbar("R_Tier 3", "Control Panel", 24, 120, nothing)         # 25 Kr/ 10¢ / 20c
cv2.createTrackbar("R_Tier 2", "Control Panel", 17, 120, nothing)         # 10 Kr/ 5¢  / 10c
cv2.createTrackbar("R_Tier 1 (Min)", "Control Panel", 0, 120, nothing)    # 5 Kr / 1¢  / 5c

print("--- Multi-Currency Closest-Match Engine Active ---")

while True:
    output = img_orig.copy()
    
    # Read Live Core Sliders
    currency_mode = cv2.getTrackbarPos("Currency Mode", "Control Panel")

    currency_map = {0: "TL", 1: "USD", 2: "EURO"}
    currency_name = currency_map[currency_mode]

    blur_val = cv2.getTrackbarPos("Median Blur", "Control Panel")
    close_val = cv2.getTrackbarPos("Closing Size", "Control Panel")
    dilate_val = cv2.getTrackbarPos("Dilate Size", "Control Panel")
    thresh_pct = cv2.getTrackbarPos("Foreground %", "Control Panel") / 100.0
    invert_bg = cv2.getTrackbarPos("Invert Background", "Control Panel")

    # Read Live Structural Size Sliders
    min_area = cv2.getTrackbarPos("Min_Alan", "Control Panel")
    val_t6 = cv2.getTrackbarPos("R_Tier 6 (Max)", "Control Panel")
    val_t5 = cv2.getTrackbarPos("R_Tier 5", "Control Panel")
    val_t4 = cv2.getTrackbarPos("R_Tier 4", "Control Panel")
    val_t3 = cv2.getTrackbarPos("R_Tier 3", "Control Panel")
    val_t2 = cv2.getTrackbarPos("R_Tier 2", "Control Panel")
    val_t1 = cv2.getTrackbarPos("R_Tier 1 (Min)", "Control Panel")

    # --- PART 1: THE SEGMENTATION ENGINE ---
    blur_k = blur_val if blur_val % 2 == 1 else blur_val + 1
    blur_k = max(1, blur_k)
    gray = cv2.medianBlur(gray_orig, blur_k)
    
    thresh_mode = cv2.THRESH_BINARY_INV if invert_bg == 1 else cv2.THRESH_BINARY
    _, thresh = cv2.threshold(gray, 0, 255, thresh_mode + cv2.THRESH_OTSU)
    
    close_k = max(1, close_val)
    filled_thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    
    dil_k = max(1, dilate_val)
    sure_background = cv2.dilate(filled_thresh, np.ones((dil_k, dil_k), np.uint8), iterations=3)
    
    center_dist = cv2.distanceTransform(filled_thresh, cv2.DIST_L2, 5)
    max_dist = center_dist.max() if center_dist.max() > 0 else 1.0
    _, sure_foreground = cv2.threshold(center_dist, thresh_pct * max_dist, 255.0, cv2.THRESH_BINARY)
    sure_foreground = np.uint8(sure_foreground)

    _, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    unknown = cv2.subtract(sure_background, sure_foreground)
    markers[unknown == 255] = 0

    markers = cv2.watershed(output, markers)

    # --- DYNAMIC DATABASE MAPPING LAYER ---
    # Based on the selector, swap the structural tiers to matching global valuations
    if currency_mode == 0:    # 🇹🇷 Turkish Lira Profile
        brackets = [
            ("5 Kr", val_t1, 0.05), ("10 Kr", val_t2, 0.10), ("25 Kr", val_t3, 0.25),
            ("50 Kr", val_t4, 0.50), ("1 TL", val_t5, 1.00), ("5 TL", val_t6, 5.00)
        ]
        dashboard_text_gen = lambda total, count: f"Toplam : {total:.2f} TL  ({int(total * 100)} Kurus)  [{count} coins]"
        
    elif currency_mode == 1:  # 🇺🇸 US Dollar Profile
        brackets = [
            ("1c", val_t1, 0.01), ("5c", val_t2, 0.05), ("10c", val_t3, 0.10),
            ("25c", val_t4, 0.25), ("50c", val_t5, 0.50), ("$1", val_t6, 1.00)
        ]
        dashboard_text_gen = lambda total, count: f"Total : ${total:.2f} USD  ({int(total * 100)} Cents)  [{count} coins]"
        
    else:                     # 🇪🇺 Euro Profile
        brackets = [
            ("5c", val_t1, 0.05), ("10c", val_t2, 0.10), ("20c", val_t3, 0.20),
            ("50c", val_t4, 0.50), ("1e", val_t5, 1.00), ("2e", val_t6, 2.00)
        ]
        dashboard_text_gen = lambda total, count: f"Total : {total:.2f} EUR  ({int(total * 100)} Cents)  [{count} coins]"

    # Filter out inactive/disabled size tiers (sliders set to 0)
    active_brackets = [b for b in brackets if b[1] > 0]

    # --- PART 2: THE CLOSEST MATCH RUNTIME ---
    total_amount = 0.0
    valid_coins_count = 0

    for label in np.unique(markers):
        if label <= 1:
            continue

        coin_mask = np.zeros(gray.shape, dtype="uint8")
        coin_mask[markers == label] = 255

        contours, _ = cv2.findContours(coin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        coin_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(coin_contour)
        
        if area < min_area:
            continue

        (x, y), radius = cv2.minEnclosingCircle(coin_contour)
        r = int(radius)
        cx, cy = int(x), int(y)

        # Apply closest match formula using the chosen active currency table
        if active_brackets:
            closest_coin = min(active_brackets, key=lambda item: abs(r - item[1]))
            label_str, val = closest_coin[0], closest_coin[2]
        else:
            label_str, val = "Unknown", 0.0

        total_amount += val
        valid_coins_count += 1

        # Draw green vector circle
        cv2.circle(output, (cx, cy), r, (55, 255, 0), 2)

        # Format label text string dynamically
        display_text = f"{label_str} R:{r}"
        (tw, th), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 2)
        cv2.putText(output, display_text, (cx - (tw // 2), cy + (th // 2)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)

    # --- PART 3: DYNAMIC DASHBOARD RE-RENDERING ---
    bar = np.full((26, output.shape[1], 3), (25, 25, 25), dtype=np.uint8)
    
    # Generate the string formatting structure from our runtime variables
    total_str = dashboard_text_gen(total_amount, valid_coins_count)
    
    (tw, _), _ = cv2.getTextSize(total_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    tx = (bar.shape[1] - tw) // 2
    cv2.putText(bar, total_str, (tx, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 140), 1, cv2.LINE_AA)

    cv2.putText(output, f"Currency: {currency_name}", (15, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (35, 25, 255), 2, cv2.LINE_4)

    final_dashboard = np.vstack([output, bar])
    cv2.imshow("Coin Detector (Watershed)", final_dashboard)

    key = cv2.waitKey(30) & 0xFF
    if key == 27 or key == ord('q'):
        break

cv2.destroyAllWindows()