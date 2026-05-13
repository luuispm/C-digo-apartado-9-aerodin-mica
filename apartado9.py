import numpy as np
import matplotlib.pyplot as plt


print("=========================================================================")
print(" OPTIMIZADOR AUTOMÁTICO DE ENTRADA EN PÉRDIDA (CS-23)")
print("=========================================================================")


def evaluar_ala(lam_val, twist_val):
    Sw, A, flecha_rad = 1.0, 11.0, np.radians(0.0)
    dz_dx = -0.0194
    Ny_semi = 30 # Aún más resolución para el cálculo del gradiente
    Ny = Ny_semi * 2
    b = np.sqrt(A * Sw)
    c0 = (2 * Sw) / (b * (1 + lam_val))
    ct = lam_val * c0
   
    y_edges = np.linspace(-b/2, b/2, Ny + 1)
    y_mid, c_mid, xc = np.zeros(Ny), np.zeros(Ny), np.zeros(Ny)
    x1, y1, x2, y2 = np.zeros(Ny), np.zeros(Ny), np.zeros(Ny), np.zeros(Ny)
   
    twist_dist = np.abs(np.linspace(-b/2, b/2, Ny+1)) / (b/2) * np.radians(twist_val)
    twist_mid = (twist_dist[:-1] + twist_dist[1:]) / 2.0


    for i in range(Ny):
        y_l, y_r = y_edges[i], y_edges[i+1]
        y_mid[i] = (y_l + y_r) / 2.0
        c_mid[i] = c0 - ((c0 - ct) / (b/2)) * abs(y_mid[i])
        x1[i], y1[i] = 0.25 * c0 + abs(y_l) * np.tan(flecha_rad), y_l
        x2[i], y2[i] = 0.25 * c0 + abs(y_r) * np.tan(flecha_rad), y_r
        xc[i] = (0.25 * c0 + abs(y_mid[i]) * np.tan(flecha_rad)) + 0.5 * c_mid[i]


    def biot_savart(x_pc, y_pc, xA, yA, xB, yB):
        rxA, ryA, rxB, ryB = x_pc-xA, y_pc-yA, x_pc-xB, y_pc-yB
        rA, rB = np.sqrt(rxA**2 + ryA**2), np.sqrt(rxB**2 + ryB**2)
        cross = rxA * ryB - rxB * ryA
        if abs(cross) < 1e-10: return 0.0
        return (1.0/(4.0*np.pi*cross))*(((xB-xA)*rxA+(yB-yA)*ryA)/rA - ((xB-xA)*rxB+(yB-yA)*ryB)/rB)


    A_mat = np.zeros((Ny, Ny))
    for i in range(Ny):
        for j in range(Ny):
            A_mat[i,j] = biot_savart(xc[i], y_mid[i], x1[j], y1[j], x2[j], y2[j]) + \
                         biot_savart(xc[i], y_mid[i], 1000, y1[j], x1[j], y1[j]) + \
                         biot_savart(xc[i], y_mid[i], x2[j], y2[j], 1000, y2[j])


    alpha_stall = np.radians(12)
    rhs = dz_dx - (alpha_stall + twist_mid)
    Gamma = np.linalg.solve(A_mat, rhs)
   
    y_coord = y_mid[Ny_semi:]
    cl_dist = (2.0 * Gamma / c_mid)[Ny_semi:]
   
    idx_max = np.argmax(cl_dist)
    estacion_norm = y_coord[idx_max] / (b/2)
   
    # Calculamos la derivada analítica en el punto usando el panel siguiente
    if idx_max < len(cl_dist) - 1:
        gradiente = (cl_dist[idx_max+1] - cl_dist[idx_max]) / (y_coord[idx_max+1] - y_coord[idx_max])
    else:
        gradiente = 0.0
       
    return estacion_norm, gradiente, y_coord, cl_dist, b/2


# -----------------------------------------------------------------------------
# BUCLE DE OPTIMIZACIÓN (LÍMITES AMPLIADOS)
# -----------------------------------------------------------------------------
lams_a_probar = np.arange(0.5, 1.05, 0.05)   # De muy estrecha (0.5) a rectangular (1.0)
torsiones_a_probar = np.arange(-4, -16.5, -0.5) # De -4º hasta unos salvajes -16º


solucion_encontrada = False


# Variables para guardar el "mejor intento"
mejor_grad = 0.0
mejor_estacion = 1.0
mejor_lam = 0.5
mejor_twist = -4.0
mejor_cl_dist = []
mejor_y_coord = []
mejor_b = 1.0


print("Buscando la configuración óptima...")


for lam_test in lams_a_probar:
    for twist_test in torsiones_a_probar:
        estacion, grad, y_coord, cl_dist, semi_b = evaluar_ala(lam_test, twist_test)
       
        # Guardamos el mejor resultado encontrado hasta el momento (el gradiente más negativo)
        if estacion <= 0.40 and grad < mejor_grad:
            mejor_grad = grad
            mejor_estacion = estacion
            mejor_lam = lam_test
            mejor_twist = twist_test
            mejor_cl_dist = cl_dist
            mejor_y_coord = y_coord
            mejor_b = semi_b


        # CONDICIONES DE LA NORMATIVA
        if estacion <= 0.40 and grad <= -0.20:
            solucion_encontrada = True
            break
    if solucion_encontrada:
        break


# IMPRESIÓN DE RESULTADOS
if solucion_encontrada:
    print(f"\n¡ÉXITO! SOLUCIÓN QUE CUMPLE LA NORMATIVA:")
else:
    print(f"\nNO SE ALCANZÓ EL -0.20. ESTA ES LA MEJOR APROXIMACIÓN:")


print(f"-> Estrechamiento (lambda): {mejor_lam:.2f}")
print(f"-> Torsión en punta:        {mejor_twist:.1f}º")
print(f"-> Estación de pérdida:     {mejor_estacion*100:.1f}% de la semienvergadura")
print(f"-> Gradiente dCl/dy:        {mejor_grad:.4f}")


# DIBUJO DE LA GRÁFICA
plt.figure(figsize=(8,5))
y_norm = mejor_y_coord / mejor_b
idx_max = np.argmax(mejor_cl_dist)


plt.plot(y_norm, mejor_cl_dist, 'b-o', linewidth=2, label=f'Ala Optimizada ($\lambda$={mejor_lam:.2f}, $\epsilon$={mejor_twist}º)')
plt.axvline(0.4, color='r', linestyle='--', label='Límite Normativa (40%)')
plt.plot(y_norm[idx_max], mejor_cl_dist[idx_max], 'ro', markersize=9, label=f'Inicio Pérdida (Grad: {mejor_grad:.3f})')


titulo = 'Distribución de $C_l(y)$ - Cumple Normativa' if solucion_encontrada else 'Distribución de $C_l(y)$ - Mejor Aproximación'
plt.title(titulo, fontsize=12, fontweight='bold')
plt.xlabel('Estación adimensional $y / (b/2)$', fontsize=11)
plt.ylabel('Coeficiente de Sustentación Local $C_l$', fontsize=11)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
