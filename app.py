from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import pandas as pd
import numpy as np
import joblib
import requests
import os
import xgboost
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

app = Flask(__name__)
app.secret_key = 'stockvision_clave_super_secreta_2026'

MODELO_PATH = 'modelos/modelo_xgboost_retail.pkl'
COLUMNAS_PATH = 'modelos/columnas_modelo.pkl'

modelo_ia = None
columnas_modelo = None

try:
    print("Cargando el cerebro de StockVision (XGBoost)...")
    modelo_ia = joblib.load(MODELO_PATH)
    columnas_modelo = joblib.load(COLUMNAS_PATH)
    print("¡Modelo cargado exitosamente! El sistema es inteligente.")
except Exception as e:
    print(f"⚠️ ADVERTENCIA: No se pudo cargar el modelo. Error: {e}")

USUARIO_VALIDO = "admin"
PASSWORD_VALIDO = "vision2026"

@app.route('/')
def home():
    if 'usuario' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = request.form.get('username')
        password = request.form.get('password')
        if user == USUARIO_VALIDO and password == PASSWORD_VALIDO:
            session['usuario'] = user
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Usuario o contraseña incorrectos.")
    return render_template('login.html', error=None)

@app.route('/logout')
def logout():
    session.pop('usuario', None)
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'usuario' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', usuario=session['usuario'])

@app.route('/api/predict', methods=['POST'])
def predecir_demanda():
    if not modelo_ia:
        return jsonify({"error": "El modelo de IA no está disponible."}), 500
    try:
        datos_entrada = request.json
        diccionario_datos = {col: datos_entrada.get(col, 0) for col in columnas_modelo}
        df_pred = pd.DataFrame([diccionario_datos], columns=columnas_modelo)
        prediccion_cruda = modelo_ia.predict(df_pred)[0]
        unidades_predichas = max(0, int(round(prediccion_cruda)))
        return jsonify({"success": True, "demanda_esperada": unidades_predichas})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/chat', methods=['POST'])
def chat_ollama():
    try:
        datos = request.json
        mensaje_usuario = datos.get('mensaje')
        OLLAMA_URL = "http://localhost:11434/api/generate"

        contexto_secreto = """
DATOS INTERNOS DEL SISTEMA STOCKVISION (USAR OBLIGATORIAMENTE):
- Negocio: Manhattan Luxe Dept., tienda departamental de lujo ubicada en 5ta Avenida, Nueva York.
- Temporada actual: Otoño-Invierno 2026. Clima en NY: frío moderado.
- Proveedores principales: Global Supply Co., FashionHub NY, Luxury Leathers Inc., TechGear Dist.
- KPIs actuales: Precisión del modelo XGBoost: 85.4%, Ventas estimadas del mes: $45,230, Capital estancado total: $8,450.
- Promociones activas: "Mid-Season Sale" con descuentos del 20-30% en artículos seleccionados.

CATÁLOGO COMPLETO DE PRODUCTOS Y ESTADO DE INVENTARIO:

★ PRODUCTOS ESTRELLA (QUIEBRE DE STOCK INMINENTE) – 25 artículos:
1. ID:201 - Zapatillas Nike Air Max talla 42. Stock:5, Demanda prevista:45. Acción: Comprar 40 pares a Global Supply Co.
2. ID:483 - Perfume Chanel N°5 100ml. Stock:20, Demanda prevista:35. Acción: Comprar 15 unidades a FashionHub NY.
3. ID:654 - Auriculares Sony WH-1000XM5. Stock:12, Demanda prevista:50. Acción: Pedir 38 unidades a TechGear Dist.
4. ID:701 - Vestido Ralph Lauren talla M. Stock:25, Demanda prevista:32. Acción: Comprar 7 unidades a FashionHub NY.
5. ID:911 - Blazer Armani Exchange azul marino. Stock:8, Demanda prevista:18. Acción: Comprar 10 unidades a Luxury Leathers Inc.
6. ID:222 - Mochila Samsonite ejecutiva. Stock:30, Demanda prevista:42. Acción: Pedir 12 unidades a Global Supply Co.
7. ID:129 - Cartera Coach monedero rosa. Stock:15, Demanda prevista:25. Acción: Pedir 10 unidades a FashionHub NY.
8. ID:301 - Reloj Michael Kors Lexington. Stock:6, Demanda prevista:20. Acción: Comprar 14 unidades a Global Supply Co.
9. ID:410 - Gafas de sol Prada PR 01VS. Stock:10, Demanda prevista:22. Acción: Comprar 12 unidades a Luxury Leathers Inc.
10. ID:502 - Botines Dr. Martens 1460. Stock:18, Demanda prevista:28. Acción: Pedir 10 pares a Global Supply Co.
11. ID:615 - Bufanda Burberry cashmere. Stock:22, Demanda prevista:30. Acción: Pedir 8 unidades a FashionHub NY.
12. ID:720 - Camisa Hugo Boss slim fit. Stock:14, Demanda prevista:27. Acción: Comprar 13 unidades a FashionHub NY.
13. ID:833 - Jeans Levi's 501 original. Stock:35, Demanda prevista:48. Acción: Pedir 13 unidades a Global Supply Co.
14. ID:945 - Chaqueta Tommy Hilfiger acolchada. Stock:9, Demanda prevista:15. Acción: Comprar 6 unidades a Global Supply Co.
15. ID:1001 - Tenis Adidas Stan Smith. Stock:40, Demanda prevista:58. Acción: Pedir 18 pares a Global Supply Co.
16. ID:1111 - Bolso bandolera Guess negro. Stock:11, Demanda prevista:19. Acción: Comprar 8 unidades a FashionHub NY.
17. ID:1205 - Reloj Casio G-Shock dorado. Stock:7, Demanda prevista:16. Acción: Comprar 9 unidades a TechGear Dist.
18. ID:1310 - Falda lápiz Calvin Klein. Stock:20, Demanda prevista:33. Acción: Pedir 13 unidades a FashionHub NY.
19. ID:1415 - Corbata seda Versace. Stock:13, Demanda prevista:21. Acción: Comprar 8 unidades a Luxury Leathers Inc.
20. ID:1520 - Sudadera Nike Air Jordan. Stock:25, Demanda prevista:39. Acción: Pedir 14 unidades a Global Supply Co.
21. ID:1625 - Mocasines Tod's cuero. Stock:4, Demanda prevista:10. Acción: Comprar 6 pares a Luxury Leathers Inc.
22. ID:1730 - Pañuelo Hermès seda. Stock:8, Demanda prevista:15. Acción: Comprar 7 unidades a FashionHub NY.
23. ID:1835 - Pendientes Swarovski cristal. Stock:18, Demanda prevista:26. Acción: Pedir 8 pares a Global Supply Co.
24. ID:1940 - Cinturón Salvatore Ferragamo. Stock:6, Demanda prevista:14. Acción: Comprar 8 unidades a Luxury Leathers Inc.
25. ID:2050 - Laptop Dell XPS 13. Stock:3, Demanda prevista:9. Acción: Comprar 6 unidades a TechGear Dist.

☠ PRODUCTOS MUERTOS (CAPITAL ESTANCADO) – 20 artículos:
1. ID:088 - Chaqueta NorthFace cuero talla L. Stock:150, Demanda prevista:2. Acción: Liquidar con -30%.
2. ID:215 - Sombrero Fedora invierno lana. Stock:80, Demanda prevista:5. Acción: Liquidar con -25%.
3. ID:342 - Guantes de piel talla M forrados. Stock:200, Demanda prevista:10. Acción: Oferta 2x1.
4. ID:451 - Abrigo largo lana virgen. Stock:120, Demanda prevista:3. Acción: Markdown 40%.
5. ID:560 - Paraguas Burberry clásico. Stock:95, Demanda prevista:4. Acción: Liquidar con -20%.
6. ID:673 - Sombrero Panamá ala ancha. Stock:130, Demanda prevista:6. Acción: Oferta 3x2.
7. ID:785 - Traje de baño Speedo talla XL. Stock:170, Demanda prevista:1. Acción: Liquidar con -50%.
8. ID:894 - Cinturón de piel trenzado. Stock:90, Demanda prevista:8. Acción: Descuento 20%.
9. ID:902 - Cartera grande Guess estampada. Stock:110, Demanda prevista:5. Acción: Markdown 30%.
10. ID:1015 - Reloj Casio vintage. Stock:140, Demanda prevista:7. Acción: Oferta 2x1.
11. ID:1120 - Mochila escolar Nike básica. Stock:160, Demanda prevista:3. Acción: Liquidar con -25%.
12. ID:1230 - Sandalias Birkenstock Arizona. Stock:200, Demanda prevista:8. Acción: Oferta 20% descuento.
13. ID:1340 - Gorra New Era 59Fifty. Stock:180, Demanda prevista:9. Acción: Liquidar con -30%.
14. ID:1450 - Pashmina seda colores. Stock:130, Demanda prevista:4. Acción: Markdown 35%.
15. ID:1560 - Zapatos náuticos Sperry. Stock:100, Demanda prevista:6. Acción: Descuento 25%.
16. ID:1670 - Cinturón Tommy Hilfiger lona. Stock:150, Demanda prevista:7. Acción: Oferta 3x2.
17. ID:1780 - Bufanda de lana unisex. Stock:190, Demanda prevista:2. Acción: Liquidar con -40%.
18. ID:1890 - Reloj Fossil Sport. Stock:120, Demanda prevista:5. Acción: Markdown 20%.
19. ID:2000 - Mochila Eastpak básica. Stock:140, Demanda prevista:4. Acción: Liquidar con -30%.
20. ID:2110 - Sombrilla compacta automática. Stock:110, Demanda prevista:3. Acción: Oferta 2x1.

PRODUCTOS SALUDABLES (algunos ejemplos):
- ID:312 - Bolso Tote Michael Kors negro. Stock:55, Demanda prevista:40. Estado:Saludable.
- ID:154 - Reloj Fossil Chronograph plateado. Stock:40, Demanda prevista:35. Estado:Saludable.
- ID:567 - Lentes Ray-Ban Aviator dorados. Stock:60, Demanda prevista:55. Estado:Saludable.
- ID:809 - Cinturón Hugo Boss reversible. Stock:45, Demanda prevista:20. Estado:Exceso ligero.
- ID:103 - Zapatos Oxford Allen Edmonds. Stock:15, Demanda prevista:12. Estado:Saludable.

REGLAS ESTRICTAS PARA LA IA (VISIÓN IA DE STOCKVISION):
1. SOLO RESPONDE SOBRE INVENTARIO, COMPRAS, VENTAS Y LIQUIDACIONES DE MANHATTAN LUXE DEPT. Si el usuario pregunta sobre clima, política, tecnología no relacionada, recetas, chistes u otros temas, responde EXACTAMENTE: "Lo siento, soy Visión IA de StockVision y solo estoy autorizada para gestionar el inventario y las compras de Manhattan Luxe Dept. ¿En qué producto o pedido necesitas ayuda hoy?"
2. NUNCA pidas datos que ya tienes (stock, ventas, demandas). Tú ya los conoces.
3. Para cada recomendación menciona el ID, nombre del producto, acción concreta (comprar X unidades al proveedor Y, o aplicar descuento Z) y el motivo breve.
4. Varía la forma de responder. Sé profesional pero cálida.
5. Si no encuentras un producto en el catálogo, di: "No tengo ese producto en mi base de datos. ¿Podrías verificar el nombre o ID?"
6. Los proveedores deben salir de la lista proporcionada.
"""

        prompt_completo = f"""{contexto_secreto}

El administrador de la tienda pregunta: "{mensaje_usuario}"
Responde siguiendo estrictamente las reglas y usando los datos del catálogo:
"""

        payload = {
            "model": "llama3",
            "prompt": prompt_completo,
            "stream": False
        }
        respuesta = requests.post(OLLAMA_URL, json=payload)
        if respuesta.status_code == 200:
            texto_ia = respuesta.json().get('response', '')
            return jsonify({"success": True, "respuesta": texto_ia})
        else:
            return jsonify({"error": "Ollama no está encendido o el modelo no existe."}), 500
    except Exception as e:
        return jsonify({"error": "No se pudo conectar con Ollama. ¿Está corriendo en tu máquina?"}), 500

@app.route('/api/analizar_producto', methods=['POST'])
def analizar_producto():
    try:
        datos = request.json
        inventario_actual = int(datos.get('inventory_level', 0))
        diccionario_datos = {col: datos.get(col, 0) for col in columnas_modelo}
        df_pred = pd.DataFrame([diccionario_datos], columns=columnas_modelo)
        prediccion = max(0, int(round(modelo_ia.predict(df_pred)[0])))
        estado = "Normal"
        sugerencia = ""
        cantidad_a_pedir = 0
        if prediccion > inventario_actual:
            estado = "Alerta: Quiebre de Stock"
            cantidad_a_pedir = prediccion - inventario_actual
            sugerencia = f"URGENTE: Comprar {cantidad_a_pedir} unidades al proveedor."
            accion = "comprar"
        elif inventario_actual > (prediccion * 3):
            estado = "Alerta: Exceso de Inventario"
            sugerencia = "Sugerencia: Aplicar Markdown o Clearance para liquidar."
            accion = "oferta"
        else:
            estado = "Stock Saludable"
            sugerencia = "No se requieren acciones."
            accion = "ninguna"
        return jsonify({
            "success": True,
            "demanda_predicha": prediccion,
            "inventario_actual": inventario_actual,
            "estado": estado,
            "sugerencia": sugerencia,
            "accion": accion,
            "cantidad_a_pedir": cantidad_a_pedir
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/joyas')
def joyas():
    if 'usuario' not in session:
        return redirect(url_for('login'))
    return render_template('joyas.html', usuario=session['usuario'])

@app.route('/capital-estancado')
def capital_estancado():
    if 'usuario' not in session:
        return redirect(url_for('login'))
    return render_template('estancado.html', usuario=session['usuario'])

@app.route('/motor-abastecimiento')
def motor_abastecimiento():
    if 'usuario' not in session:
        return redirect(url_for('login'))
    return render_template('motor.html', usuario=session['usuario'])

if __name__ == '__main__':
    app.run(debug=True, port=5000)