from sklearn.datasets import fetch_lfw_people

lfw = fetch_lfw_people(min_faces_per_person=5, resize=0.5, color=True)
print("Images:", lfw.images.shape)
print("Names:", len(lfw.target_names))
