import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
from matplotlib.pyplot import figure


def get_eigs(matrix):
    eig_values, eig_vectors = np.linalg.eig(matrix)
    eig_values = np.real(eig_values)
    eig_vectors = np.real(eig_vectors)
    is_close = []
    for i in range(len(eig_values)):
        eig_vector = eig_vectors[:, i]
        matrix_vector = matrix @ eig_vector
        value_vector = eig_values[i] * eig_vector
        is_close.append(np.allclose(matrix_vector, value_vector))
    return eig_vectors, eig_values, is_close

def task2(image):
    image_raw = imread(image)
   # print(image_raw.shape)
    #print(image_raw)
    image_sum = image_raw.sum(axis=2)
    #print(image_sum)
    image_bw = image_sum/image_sum.max()
    #print(image_bw.max())
    #print(image_bw.shape)
    #print(image_bw)

    C = image_bw - np.mean(image_bw, axis=0)#centralized matrix (1 step of PCA)
    N = C.shape[0]
    CV = (1 / (N - 1)) * (C.T @ C)


    eig_val, eig_vec = np.linalg.eig(CV)
    eig_values = np.real(eig_val)
    eig_vectors = np.real(eig_vec)

    in_increasing = np.argsort(eig_values)
    in_decreasing = in_increasing[::-1]
    sorted_values = eig_values[in_decreasing]
    sorted_vectors = eig_vectors[:, in_decreasing]
    print(sorted_vectors[0])
    tot_var = sum(eig_values)
    cum_vars = []

    i=0
    for eig_value in sorted_values:
        if len(cum_vars) == 0:
            cum_vars.append(eig_value/tot_var)
        else:
            cum_vars.append(cum_vars[-1] + eig_value / tot_var)
        i+=1

    near_cumulative_variance = 0
    for cum in cum_vars:
        if cum >= 0.95:
            near_cumulative_variance = cum_vars.index(cum)
            break


    cumulative_variance = np.array(cum_vars)
    num_components = len(cumulative_variance)
    component_indices = np.arange(1, num_components + 1)

    plt.figure()
    plt.plot(component_indices,cumulative_variance * 100,linestyle='-')
    plt.title('Cumulative Variance explained by components')
    plt.xlabel('Principal components')
    plt.ylabel('Cumulative Variance (%)')

    plt.axhline(y=cum_vars[near_cumulative_variance] * 100,  color='red', linestyle='--')
    plt.axvline(x=near_cumulative_variance+1,  color='black', linestyle='--')

    plt.show()
 #Reconstruction
    V = sorted_vectors[:, 0:(near_cumulative_variance+1)//2]
    C_compressed = C @ V
    C_reconstructed_center = C_compressed @ V.T

    # Додаємо вектор середніх значень назад (децентралізація)
    # mean_vector має бути доступний. np.tile або просто додавання (NumPy сам виконає broadcast)
    image_reconstructed1 = C_reconstructed_center + np.mean(image_bw, axis=0)

    # Обмеження значень: пікселі мають бути в діапазоні [0, 1] або [0, 255]
    # Оскільки image_bw був у [0, 1], ми обмежуємо результат
    image_reconstructed1 = np.clip(image_reconstructed1, 0, 1)


    #next reconstructions:
    V = sorted_vectors[:, 0:(near_cumulative_variance + 1) // 4]
    C_compressed = C @ V
    C_reconstructed_center = C_compressed @ V.T

    # Додаємо вектор середніх значень назад (децентралізація)
    # mean_vector має бути доступний. np.tile або просто додавання (NumPy сам виконає broadcast)
    image_reconstructed2 = C_reconstructed_center + np.mean(image_bw, axis=0)

    # Обмеження значень: пікселі мають бути в діапазоні [0, 1] або [0, 255]
    # Оскільки image_bw був у [0, 1], ми обмежуємо результат
    image_reconstructed2 = np.clip(image_reconstructed2, 0, 1)

    V = sorted_vectors[:, 0:(near_cumulative_variance + 1) // 8]
    C_compressed = C @ V
    C_reconstructed_center = C_compressed @ V.T

    # Додаємо вектор середніх значень назад (децентралізація)
    # mean_vector має бути доступний. np.tile або просто додавання (NumPy сам виконає broadcast)
    image_reconstructed3 = C_reconstructed_center + np.mean(image_bw, axis=0)

    # Обмеження значень: пікселі мають бути в діапазоні [0, 1] або [0, 255]
    # Оскільки image_bw був у [0, 1], ми обмежуємо результат
    image_reconstructed3 = np.clip(image_reconstructed3, 0, 1)

    V = sorted_vectors[:, 0:(near_cumulative_variance + 1) // 12]
    C_compressed = C @ V
    C_reconstructed_center = C_compressed @ V.T

    # Додаємо вектор середніх значень назад (децентралізація)
    # mean_vector має бути доступний. np.tile або просто додавання (NumPy сам виконає broadcast)
    image_reconstructed4 = C_reconstructed_center + np.mean(image_bw, axis=0)

    # Обмеження значень: пікселі мають бути в діапазоні [0, 1] або [0, 255]
    # Оскільки image_bw був у [0, 1], ми обмежуємо результат
    image_reconstructed4 = np.clip(image_reconstructed4, 0, 1)

    V = sorted_vectors[:, 0:(near_cumulative_variance + 1)]
    C_compressed = C @ V
    C_reconstructed_center = C_compressed @ V.T

    # Додаємо вектор середніх значень назад (децентралізація)
    # mean_vector має бути доступний. np.tile або просто додавання (NumPy сам виконає broadcast)
    image_reconstructed5 = C_reconstructed_center + np.mean(image_bw, axis=0)

    # Обмеження значень: пікселі мають бути в діапазоні [0, 1] або [0, 255]
    # Оскільки image_bw був у [0, 1], ми обмежуємо результат
    image_reconstructed5 = np.clip(image_reconstructed5, 0, 1)





    plt.figure(figsize=(12, 5))

    # Оригінальне зображення (для порівняння)
    plt.subplot(2, 3, 1)
    plt.imshow(image_bw, cmap='gray')
    plt.title(f'Original: {image_bw.shape[1]}')
    #plt.axis('off')

    # Реконструйоване зображення 1
    plt.subplot(2, 3, 2)
    plt.imshow(image_reconstructed1, cmap='gray')
    plt.title(f'Components:{(near_cumulative_variance+1)//2}')
    #plt.axis('off')

    plt.subplot(2, 3, 3)
    plt.imshow(image_reconstructed2, cmap='gray')
    plt.title(f'Components:{(near_cumulative_variance + 1) // 4}')

    plt.subplot(2, 3, 4)
    plt.imshow(image_reconstructed3, cmap='gray')
    plt.title(f'Components:{(near_cumulative_variance + 1) // 8}')

    plt.subplot(2, 3, 5)
    plt.imshow(image_reconstructed4, cmap='gray')
    plt.title(f'Components:{(near_cumulative_variance + 1) // 12}')

    plt.subplot(2, 3, 6)
    plt.imshow(image_reconstructed5, cmap='gray')
    plt.title(f'Components:{(near_cumulative_variance + 1)}')
    plt.tight_layout()
    plt.show()

    return cum_vars, i




#cums , num = task2("puppy.jpeg")

#print(cums)
#print(len(cums))
#print(num)


def encrypt_message(message, key_matrix):
    message_vector = np.array([ord(char) for char in message])
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), np.linalg.inv(eigenvectors))
    encrypted_vector = np.dot(diagonalized_key_matrix, message_vector)
    return encrypted_vector
def decrypt_message(encrypt_vector, key_matrix):
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    eig_values_for_diagonal_inv = eigenvalues.copy()
    for i in range(len(eigenvalues)):
        if eigenvalues[i] != 0:
            eig_values_for_diagonal_inv[i]= 1.0/eigenvalues[i]
        else:
            eig_values_for_diagonal_inv[i] = 0.0

    diagonal_inv = np.diag(eig_values_for_diagonal_inv)
    inverse_diagonalized_key_matrix = np.dot(np.dot(eigenvectors, diagonal_inv), np.linalg.inv(eigenvectors))

    decrypted_vector = np.dot(inverse_diagonalized_key_matrix, encrypt_vector)
    decrypted_vector = np.real(decrypted_vector)
    decrypted_vector_int = np.round(decrypted_vector).astype(int)
    message = "".join([chr(code) for code in decrypted_vector_int])
    return message

message = "Hello World!"
key_matrix = np.random.randint(0, 256, (len(message), len(message)))
dec = decrypt_message(encrypt_message(message, key_matrix), key_matrix)
print(dec)