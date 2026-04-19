import cv2
import pickle

# Senin görsellerindeki park yeri oranlarına göre genişlik ve yükseklik
# Kutular tam oturmazsa bu değerleri güncelleyebilirsin
WIDTH, HEIGHT = 15, 20 

try:
    with open('CarParkPos', 'rb') as f:
        pos_list = pickle.load(f)
except:
    pos_list = []

def mouse_click(events, x, y, flags, params):
    if events == cv2.EVENT_LBUTTONDOWN:
        pos_list.append((x, y))
    if events == cv2.EVENT_RBUTTONDOWN:
        for i, pos in enumerate(pos_list):
            x1, y1 = pos
            if x1 < x < x1 + WIDTH and y1 < y < y1 + HEIGHT:
                pos_list.pop(i)
    
    with open('CarParkPos', 'wb') as f:
        pickle.dump(pos_list, f)

while True:
    # Senin boş otopark görselin
    img = cv2.imread('parking_lot_empty.jpg') 
    
    for pos in pos_list:
        cv2.rectangle(img, pos, (pos[0] + WIDTH, pos[1] + HEIGHT), (255, 0, 255), 2)

    cv2.imshow("Parking Space Picker", img)
    cv2.setMouseCallback("Parking Space Picker", mouse_click)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()