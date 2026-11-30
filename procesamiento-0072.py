import cv2
import numpy as np
import math

print("catherine rascon = 0072")

# =========================================================================
# CARGA DE CLASIFICADORES EN CASCADA PRE-ENTRENADOS (Paso 3 de la guía)
# =========================================================================
# Clasificadores principales recomendados en el artículo
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Clasificadores de respaldo sugeridos en la guía (útiles si usan gafas/visores)
face_cascade_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
eyes_cascade_glasses = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')

# Lista explícita con las dos imágenes solicitadas
imagenes = ["piloto.jpg", "astronauta.jpg"]

for nombre_archivo in imagenes:
    base = nombre_archivo.split(".")[0]
    print(f"\n{'='*60}")
    print(f"[0072] INICIANDO PROCESAMIENTO DE IMAGEN: {nombre_archivo}")
    print(f"{'='*60}")

    # =========================================================================
    # 1. CARGA DE IMÁGENES (Color y aislamiento de canales BGR)
    # =========================================================================
    img_color = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)
    if img_color is None:
        print(f"[0072] ERROR: No se encontró el archivo '{nombre_archivo}' en la carpeta.")
        continue

    print(f"[0072] 1a. Carga a color ({nombre_archivo}) -> Dimensiones (alto, ancho, canales): {img_color.shape}")
    cv2.imshow(f"0072 - 1a. Original ({nombre_archivo})", img_color)
    cv2.waitKey(0)

    # Aislamiento del canal verde (índice 1 en BGR: Azul=0, Verde=1, Rojo=2)
    canal_verde = img_color[:, :, 1]
    print(f"[0072] 1b. Canal verde aislado ({nombre_archivo}) -> Guardado como {base}_1_canal_verde.jpg")
    cv2.imwrite(f"{base}_1_canal_verde.jpg", canal_verde)
    cv2.imshow(f"0072 - 1b. Canal Verde ({nombre_archivo})", canal_verde)
    cv2.waitKey(0)

    # =========================================================================
    # 2. VERSIÓN EN ESCALA DE GRISES
    # =========================================================================
    img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)
    print(f"[0072] 2. Escala de grises ({nombre_archivo}) -> Dimensiones (1 canal): {img_gray.shape}")
    cv2.imwrite(f"{base}_2_gris.jpg", img_gray)
    cv2.imshow(f"0072 - 2. Escala de Grises ({nombre_archivo})", img_gray)
    cv2.waitKey(0)

    # =========================================================================
    # 3. DETECCIÓN DE ROSTRO Y OJOS (Haar Cascades)
    # =========================================================================
    img_deteccion = img_color.copy()
    faces_detected = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

    # Si falla el clasificador default, probar con el segundo clasificador (como sugiere la guía)
    if len(faces_detected) == 0:
        faces_detected = face_cascade_alt.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

    print(f"[0072] 3. Detección en {nombre_archivo} -> Rostros detectados: {len(faces_detected)}")

    angulo = 0.0
    if len(faces_detected) > 0:
        (x, y, w, h) = faces_detected[0]
        # Rectángulo verde (0, 255, 0) alrededor del rostro
        cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Reducir búsqueda de ojos al rectángulo de la cara
        roi_gray = img_gray[y:y+h, x:x+w]
        eyes = eyes_cascade.detectMultiScale(roi_gray)

        # Respaldo con clasificador para gafas/visores si detecta menos de 2 ojos
        if len(eyes) < 2:
            eyes_glasses = eyes_cascade_glasses.detectMultiScale(roi_gray)
            if len(eyes_glasses) >= len(eyes):
                eyes = eyes_glasses

        print(f"[0072]    Ojos detectados en {nombre_archivo}: {len(eyes)}")

        centros_ojos = []
        for (ex, ey, ew, eh) in eyes:
            # Rectángulo blanco (255, 255, 255) alrededor de cada ojo
            cv2.rectangle(img_deteccion, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)
            centros_ojos.append((x + ex + ew // 2, y + ey + eh // 2))

        # Calcular ángulo entre los dos ojos para enderezar
        if len(centros_ojos) >= 2:
            # Ordenar de izquierda a derecha según coordenada X
            centros_ojos.sort(key=lambda punto: punto[0])
            ojo_izq, ojo_der = centros_ojos[0], centros_ojos[1]
            dy = ojo_der[1] - ojo_izq[1]
            dx = ojo_der[0] - ojo_izq[0]
            angulo = math.degrees(math.atan2(dy, dx))
    else:
        print(f"[0072]    Aviso en {nombre_archivo}: Haar Cascade no detectó rostro humano.")

    cv2.imwrite(f"{base}_3_deteccion.jpg", img_deteccion)
    cv2.imshow(f"0072 - 3. Deteccion ({nombre_archivo})", img_deteccion)
    cv2.waitKey(0)

    # =========================================================================
    # 4. ENDEREZAR UNA IMAGEN (Rotación afín en 2 pasos)
    # =========================================================================
    rows, cols = img_color.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
    img_rotated = cv2.warpAffine(img_color, M, (cols, rows))
    print(f"[0072] 4. Enderezado ({nombre_archivo}) -> Rotación aplicada: {angulo:.2f}°")
    cv2.imwrite(f"{base}_4_enderezada.jpg", img_rotated)
    cv2.imshow(f"0072 - 4. Enderezada ({nombre_archivo})", img_rotated)
    cv2.waitKey(0)

    # =========================================================================
    # 5. RECORTE DE LA CARA (Re-detección en imagen enderezada + padding p)
    # =========================================================================
    img_rotated_gray = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
    faces_rotated = face_cascade.detectMultiScale(img_rotated_gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces_rotated) == 0:
        faces_rotated = face_cascade_alt.detectMultiScale(img_rotated_gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces_rotated) > 0:
        (x, y, w, h) = faces_rotated[0]
        p = 10  # Relleno adicional (padding) recomendado en la guía
        y1 = max(0, y - p + 1)
        y2 = min(rows, y + h + p)
        x1 = max(0, x - p + 1)
        x2 = min(cols, x + w + p)
        img_crop = img_rotated[y1:y2, x1:x2]
        print(f"[0072] 5. Recorte ({nombre_archivo}) -> Área recortada con padding p={p}: {img_crop.shape}")
    else:
        img_crop = img_rotated.copy()
        print(f"[0072] 5. Recorte ({nombre_archivo}) -> Sin coordenadas de rostro, se conserva completa.")

    cv2.imwrite(f"{base}_5_recorte.jpg", img_crop)
    cv2.imshow(f"0072 - 5. Recorte ({nombre_archivo})", img_crop)
    cv2.waitKey(0)

    # =========================================================================
    # 6. REDIMENSIONAMIENTO DE IMÁGENES (Resize con interpolación adecuada)
    # =========================================================================
    tamano_objetivo = (300, 300)
    alto_actual, ancho_actual = img_crop.shape[:2]

    # La guía recomienda INTER_AREA para reducir e INTER_LINEAR para agrandar
    if ancho_actual > tamano_objetivo[0] or alto_actual > tamano_objetivo[1]:
        metodo_interp = cv2.INTER_AREA
        nombre_interp = "INTER_AREA (reducción)"
    else:
        metodo_interp = cv2.INTER_LINEAR
        nombre_interp = "INTER_LINEAR (ampliación)"

    img_resized = cv2.resize(img_crop, tamano_objetivo, interpolation=metodo_interp)
    print(f"[0072] 6. Redimensionamiento ({nombre_archivo}) -> {img_resized.shape} usando {nombre_interp}")
    cv2.imwrite(f"{base}_6_redimensionada.jpg", img_resized)
    cv2.imshow(f"0072 - 6. Redimensionada 300x300 ({nombre_archivo})", img_resized)
    cv2.waitKey(0)

    # =========================================================================
    # 7. NORMALIZACIÓN (Visual y Estadística por canal para Red Neuronal)
    # =========================================================================
    # 7a. Normalización visual Min-Max (0 a 255) para corregir brillo/contraste
    norm_img = np.zeros((300, 300))
    norm_img = cv2.normalize(img_resized, norm_img, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(f"{base}_7_normalizada_visual.jpg", norm_img)
    cv2.imshow(f"0072 - 7. Normalizada Visual ({nombre_archivo})", norm_img)
    cv2.waitKey(0)

    # 7b. Normalización estadística por canal para entrada de Red Neuronal (media 0, std 1)
    img_float = img_resized.astype(np.float32)
    media_canal = np.mean(img_float, axis=(0, 1))
    std_canal = np.std(img_float, axis=(0, 1))
    img_nn_ready = (img_float - media_canal) / (std_canal + 1e-7)

    print(f"[0072] 7. Normalización ({nombre_archivo}) -> Visual guardada y tensor NN listo:")
    print(f"       Shape: {img_nn_ready.shape} | Media por canal: {np.round(np.mean(img_nn_ready, axis=(0, 1)), 4)} | Std: {np.round(np.std(img_nn_ready, axis=(0, 1)), 4)}")

    # Cerrar las ventanas de la imagen actual antes de pasar a la siguiente
    cv2.destroyAllWindows()

print("\n[0072] Proceso finalizado exitosamente para piloto.jpg y astronauta.jpg.")
