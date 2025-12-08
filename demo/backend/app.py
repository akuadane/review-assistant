from flask import Flask, jsonify, request
from flask_cors import CORS
import random
from dotenv import load_dotenv
from dedalus_labs import AsyncDedalus, DedalusRunner
from model_services import predict_orientation_xlm_roberta, predict_orientation

load_dotenv()



app = Flask(__name__)
CORS(app)

client = AsyncDedalus()
runner = DedalusRunner(client)

# Test data samples (actual_orientation uses model scale: -1, 0, 1)
TEST_SAMPLES =[
    {
    "id": 43,
    "text": "El artículo aborda un problema contingente y muy relevante, e incluye tanto un diagnóstico nacional de uso de buenas prácticas como una solución. El lenguaje es adecuado. El artículo se siente como la concatenación de tres artículos diferentes.",
    "confidence": 4,
    "evaluation": 1,
    "actual_orientation": 0,
    "language": "es",
    "translation": "The article addresses a timely and highly relevant problem, and includes both a national diagnosis of the use of best practices and a solution. The language is appropriate. The article feels like a concatenation of three different articles."
},
{
    "id": 50,
    "text": "This paper aims to show new deployment alternative for recommender systems. It's a good job. It is clear and very detailed. There are inconsistencies in the notation that should be improved.",
    "confidence": 3,
    "evaluation": 2,
    "actual_orientation": 1,
    "language": "en"
},
{
    "id": 61,
    "text": "The paper is well structured. It follows a logical sequence of sections. The paper does not fit the conference template. The English grammar is poor and makes the paper difficult to read.",
    "confidence": 3,
    "evaluation": 0,
    "actual_orientation": -1,
    "language": "en"
},
    {
        "id": 84,
        "text": "El artículo presenta un estudio de la percepción que tienen los ingenieros de requisitos (noveles y expertos) en relación a la efectividad de las diferentes técnicas de educción  para el descubrimiento de los requisitos en un proyecto de desarrollo de software.  El articulo trata un tema que merece cierta atención ante la gran cantidad de técnicas de educción que existen y la desorientación de los ingenieros de requisitos respecto de cuál utilizar en un determinado contexto.  El estudio realizado considera como noveles Ingenieros que no tienen conocimiento de técnicas de educción y uno de los atributos que debe ser calificado como base del estudio comparativo, es precisamente su experiencia. De hecho como conclusión se expresa que “una más amplia formación y principalmente de tipo práctica, es necesaria para que los ingenieros noveles puedan decidir….”, eso es de Perogrullo. Debería ser considera una gama mayor de atributos del contexto como los sugeridos en [14], que permitan conclusiones más veraces.",
        "confidence": 4,
        "evaluation": 1,
        "actual_orientation": 0,
        "language": "es",
        "translation": "The article presents a study of the perception that requirements engineers (novices and experts) have regarding the effectiveness of different elicitation techniques for discovering requirements in a software development project. The article addresses a topic that deserves attention given the large number of elicitation techniques that exist and the disorientation of requirements engineers regarding which one to use in a given context. The study considers as novices Engineers who have no knowledge of elicitation techniques, and one of the attributes that must be rated as the basis of the comparative study is precisely their experience. In fact, as a conclusion it states that 'broader training, mainly practical, is necessary for novice engineers to decide...', that is obvious. A wider range of context attributes should be considered, such as those suggested in [14], to allow more accurate conclusions."
    },
    {
        "id": 85,
        "text": "Es un estudio realizado bajo una metodología formal (técnica de emparrillado). El objetivo tras el estudio es mejorar la preparación de estrategias para la formación en técnicas de educción de requisitos, lo cual es un aporte dada la relevancia de la Ingeniería de Requisitos en el desarrollo de software. El estudio cubre una amplia variedad de técnicas de educción, entre las cuales se incorporan las más utilizadas en la práctica.  El estudio se aplicó a personas que pertenecen a una única institución (Universidad Politécnica de Madrid), sin duda esto es una limitante ya que todos tienen exactamente la misma formación, sería interesante aplicar el estudio a ingenieros noveles con diferentes formaciones. Las conclusiones obtenidas del estudio no son novedosas, confirman lo que por lógica se podía esperar.",
        "confidence": 4,
        "evaluation": 1,
        "actual_orientation": 0,
        "language": "es",
        "translation": "It is a study conducted under a formal methodology (repertory grid technique). The objective behind the study is to improve the preparation of strategies for training in requirements elicitation techniques, which is a contribution given the relevance of Requirements Engineering in software development. The study covers a wide variety of elicitation techniques, among which the most commonly used in practice are included. The study was applied to people belonging to a single institution (Polytechnic University of Madrid), undoubtedly this is a limitation since they all have exactly the same training; it would be interesting to apply the study to novice engineers with different backgrounds. The conclusions obtained from the study are not novel; they confirm what could logically be expected."
    },
    {
        "id": 91,
        "text": "El artículo propone en forma general una arquitectura basada en la  plataforma Windows Azure para desarrollar aplicaciones para Cloud Computing, el cual es un paradigma muy actual en las tecnologías de la computación.  Se apreciaría algunos indicadores o comparaciones de porqué usar Windows Azure y no otras plataformas para aplicaciones en Cloud Computing.  El uso de Windows Azure para el desarrollo de una aplicación para Cloud Computing no me parece muy original y la arquitectura planteada se basa en MVC, el cual es ampliamente usado en el área de desarrollo de aplicaciones.  El artículo describe en forma muy general los conceptos de Cloud Computing, MVC, Web Services y REST.  El tema de Cloud Computing es un paradigma actual de la computación, y desde ese punto de vista, el artículo es relevante.  Se apreciaría definir los acrónimos al menos una vez, definir si se hablará de \"la cloud\" o \"el cloud\", referencias en la sección de \"Arquitectura Propuesta\" y algunas figuras que mostraran la arquitectura propuesta.",
        "confidence": 4,
        "evaluation": 0,
        "actual_orientation": -1,
        "language": "es",
        "translation": "The article proposes in general terms an architecture based on the Windows Azure platform for developing Cloud Computing applications, which is a very current paradigm in computing technologies. Some indicators or comparisons of why to use Windows Azure and not other platforms for Cloud Computing applications would be appreciated. The use of Windows Azure for developing a Cloud Computing application does not seem very original to me, and the proposed architecture is based on MVC, which is widely used in the application development area. The article describes in very general terms the concepts of Cloud Computing, MVC, Web Services and REST. The topic of Cloud Computing is a current computing paradigm, and from that point of view, the article is relevant. It would be appreciated to define acronyms at least once, define whether 'the cloud' will be discussed, references in the 'Proposed Architecture' section, and some figures showing the proposed architecture."
    },
    {
        "id": 94,
        "text": "The paper introduces a segmentation procedure for breast tissue images using SVM.  General comments:  a) Concerning the proposed approach: The segmentation method introduced only considers local color/gray value information. Perhaps introducing other features related to the membrane's local (e.g. the membrane has symmetry properties that can be exploited) or global (e.g. continuity, approximately circular shape) properties may improve the segmentation results.  Feature selection is also a key component to improve performance. Use a feature selection procedure.  b) Concerning the experimentation: You should describe the experiments with sufficient detail so others can replicate them: a) Make your data publicly available b) Explain how you have selected the classifier's parameters (parameter selection in an SVM is critical and may improve notably the performance).  You should join Figs 10 and 9 in a single plot so we can better see the differences.  You only provide qualitative segmentation results (Figs. 12, 14, 15), but quantitative results are also very important. Specially when it comes to comparisons. You should quantitatively compare your algorithm with other competing works in the literature.  c) Concerning paper organization: The paper is well written and clearly introduces the problem, describes the relevant literature and presents the solution. I have a few comments concerning the paper organization: a) Problem statement and literature review (intro and theoretical framework sections) are in my opinion a bit long, compared to other important sections, e.g. feature extraction and experimentation which are just one paragraph each. b) Although English is in general correct, there are some small mistakes that could be solved by having it read by a professional. c) There are two \"proposed method\" sections  Well written paper. Good literature review.  It only shows very preliminary results.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 0,
        "language": "en"
    },
    {
        "id": 95,
        "text": "Este trabajo muestra un enfoque de segmentación de imágenes de tejido mamario para la clasificación binaria de pixels de una imagen mediante SVM, para determinar la presencia o ausencia de la tinción de las membranas de las células cancerígenas Este trabajo es interesante y valorable, debido a la dificultad de la obtención de este tipo de imágenes y por el enfoque interdisciplinario, presentando además un interesante trabajo futuro. Se encuentra bien escrito y los resultados mostrados aunque parciales parecen correctos y justificados.  Verificar redacción y tipografía de la página 4 en sus párrafos primero y penúltimo. La principal debilidad de este trabajo puede ser la baja cantidad de imágenes de prueba y la falta de comparación con otros métodos. También sería deseable mostrar resultados generales de la clasificación y no sólo del proceso de validación. Además, las propiedades explicadas en  la tabla de puntaje (completitud e intensidad) no son utilizadas directamente en el proceso de clasificación.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "es",
        "translation": "This work shows a breast tissue image segmentation approach for binary pixel classification using SVM to determine the presence or absence of staining in cancer cell membranes. This work is interesting and valuable due to the difficulty of obtaining this type of images and the interdisciplinary approach, also presenting interesting future work. It is well written and the results shown, although partial, appear correct and justified. Check writing and typography on page 4 in the first and second-to-last paragraphs. The main weakness of this work may be the low number of test images and the lack of comparison with other methods. It would also be desirable to show general classification results and not just the validation process. Additionally, the properties explained in the score table (completeness and intensity) are not directly used in the classification process."
    },
    {
        "id": 96,
        "text": "The paper presents a medical test based on images of tissue sections. The approach proposed to cancer cells segmentation (membrane localisation) is based on local pixel features and SVM classification.  The paper describes quite well the practical problem it deals with (cancer cells segmentation on images) and it is generally well written.  - The paper approach described in the paper seems a first try on the problem and follows others in a quite similar (but new) problem. Moreover, the paper concludes that the proposed approach is not good enough.  - The features used for classification lacks of frequency information around each pixel (although it used the first derivative with sobel). Most texture descriptors in the literature use frequency information from gabor wavelets, fourier coefficients, DCT, etc. Why not use this kind of information? Why you have chosen this 7 features and not other ones? The paper lacks of experimental evaluation on different features sets.",
        "confidence": 4,
        "evaluation": 1,
        "actual_orientation": -1,
        "language": "en"
        
    },
    {
        "id": 108,
        "text": "Este trabajo muestra los resultados del desarrollo de un CBIR basado en los índices de distancias métricas, comparándolo con sistemas existentes a través de la precisión de recuperación y comparando los resultados de eficiencia en tiempo para distintos enfoques de indexación como GNAT, NAT, etc. El trabajo aborda un problema importante de los sistemas de recuperación, su estructura es correcta y los resultados aparentan ser fundamentados.  Quizás los criterios de evaluación no son suficientes para poder determinar la superioridad de un enfoque sobre otro, aunque los autores reconocen las principales falencias respecto a este punto y visualizan trabajos futuros en esta dirección. La explicación de la sección 2.3, sobre la precisión, es poco clara en definir como se conoce de ante mano sobre las correctas imágenes más similares a una consulta para poder calcular la precisión. Los gráficos de tiempo de la figura 3, no indican la escala.",
        "confidence": 4,
        "evaluation": 2,
        "actual_orientation": 1,
        "language": "es",
        "translation": "This work shows the results of developing a CBIR based on metric distance indices, comparing it with existing systems through retrieval precision and comparing efficiency results in time for different indexing approaches such as GNAT, NAT, etc. The work addresses an important problem of retrieval systems, its structure is correct and the results appear to be well-founded. Perhaps the evaluation criteria are not sufficient to determine the superiority of one approach over another, although the authors acknowledge the main shortcomings in this regard and envision future work in this direction. The explanation in section 2.3 about precision is unclear in defining how the correct most similar images to a query are known beforehand to calculate precision. The time graphs in figure 3 do not indicate the scale."
    },
    {
        "id": 109,
        "text": "El artículo trata la construcción de sistemas de recuperación de imágenes basada en el contenido (de las imágenes), CBIR. Se introduce el problema del CBIR y se presentan algunos algoritmos que permiten acelerar las búsquedas de vecinos más cercanos a un vector de entrada (correspondiente a una imagen) en el espacio de características elegido para representar las imágenes.  Se utilizan características basadas en el color, la respuesta en frecuencia y globales para cada uno de los cuadros locales en los que se divide una imagen de entrada. De esta forma se introduce información de diferentes tipos al sistema CBIR para representar las imágenes.  - El artículo no delimita claramente sus aportaciones. Parece que se aporta algo en cuanto al espacio de características en el que se representan las imágenes y también parece que aporta algo en los algoritmos y estructuras de datos necesarias para acelerar las búsquedas en espacios métricos.  - En general el artículo emplea poco espacio en explicar la aproximación propuesta a CBIR (se dan dos referencias a tesis de máster). En las conclusiones se presentan resultados experimentales, cuando claramente deberían ir en una sección anterior con los experimentos.  - En cuanto a las características visuales empleadas para representar una imagen:    Se echan en falta experimentos que permitan establecer lo que aporta cada una de las características que se plantea utilizar. Esto es, creo que es importante responder a la pregunta ¿Por qué estas y no otras? y también a la pregunta ¿Es alguna de ellas redundante y se podría dejar de utilizar? Si bien es cierto que se utiliza un procedimiento de selección de características, se echa de menos un experimento estableciendo cuál es el efecto de la selección ¿Cuánto se gana en tasa de acierto sobre la utilización del vector completo?  Parece que el espacio de características después de la selección tiene una dimensión de 3078 (sección 2.4). ¿Es así o las 3078 características se han extraído \"manualmente\"?  - No se entiende el experimento de comparación de sistemas CBIR (sección 2.3). ¿Qué se hace con las 100 imágenes comunes a las bases de datos? ¿Se hace la misma query en todos los sistemas y se mide la precisión y recall utilizando únicamente las 100 imágenes comunes cuando aparecen o no en la respuesta del sistema? Eso no está explicado en absoluto en el artículo.  - Cuando se da un dato como la sensibilidad y especificidad en las conclusiones, hay que decir sobre qué conjunto de datos se ha probado. Es posible hacer una prueba sobre unos datos y obtener un resultado completamente diferente sobre otros. Por tanto sensibilidad y especificidad sin referencia a los datos de los que se ha obtenido carecen de sentido.  - A este revisor le parece que un artículo sobre CBIR no debería pasar por alto desarrollos en Visión por Computadora basados en características locales (ya clásicos) como:    Sivic, J. and Zisserman, A.   Video Google: A Text Retrieval Approach to Object Matching in Videos   Proceedings of the IEEE International Conference on Computer Vision (2003)    D. Nistér and H. Stewénius,   Scalable recognition with a vocabulary tree   Proceedings of the IEEE International Conference on Computer Vision and Pattern Recognition (2006)    - Algunas de las referencias, como la [10,11,13], están incompletas ¿A qué se refieren? ¿Un artículo? ¿Un sistema de ejemplo funcionando en una URL?    - El sistema funcionando en la URL que refieren los autores da fallos de ejecución cuando se intenta probar con imágenes extraídas de google images.",
        "confidence": 3,
        "evaluation": 0,
        "actual_orientation": -1,
        "language": "es",
        "translation": "The article deals with the construction of content-based image retrieval systems (CBIR). The CBIR problem is introduced and some algorithms are presented that allow accelerating nearest neighbor searches to an input vector (corresponding to an image) in the chosen feature space to represent images. Color-based features, frequency response, and global features are used for each of the local frames into which an input image is divided. This way, different types of information are introduced into the CBIR system to represent images. - The article does not clearly delimit its contributions. It seems to contribute something regarding the feature space in which images are represented and also seems to contribute something in the algorithms and data structures needed to accelerate searches in metric spaces. - In general, the article uses little space to explain the proposed CBIR approach (two references to master's theses are given). In the conclusions, experimental results are presented, when they should clearly go in a previous section with the experiments. - Regarding the visual features used to represent an image: Experiments are missing that would establish what each of the proposed features contributes. That is, I think it is important to answer the question: Why these and not others? and also: Is any of them redundant and could be left out? While it is true that a feature selection procedure is used, an experiment establishing the effect of selection is missing. How much is gained in accuracy rate over using the complete vector? It seems that the feature space after selection has a dimension of 3078 (section 2.4). Is this so or have the 3078 features been extracted 'manually'? - The CBIR system comparison experiment (section 2.3) is not understood. What is done with the 100 images common to the databases? Is the same query made in all systems and precision and recall measured using only the 100 common images when they appear or not in the system's response? This is not explained at all in the article. - When giving data such as sensitivity and specificity in the conclusions, it must be stated on which data set it was tested. It is possible to run a test on some data and obtain a completely different result on others. Therefore, sensitivity and specificity without reference to the data from which they were obtained are meaningless. - This reviewer believes that a CBIR article should not overlook developments in Computer Vision based on local features (now classic) such as: Sivic, J. and Zisserman, A. Video Google: A Text Retrieval Approach to Object Matching in Videos. Proceedings of the IEEE International Conference on Computer Vision (2003). D. Nistér and H. Stewénius, Scalable recognition with a vocabulary tree. Proceedings of the IEEE International Conference on Computer Vision and Pattern Recognition (2006). - Some references, such as [10,11,13], are incomplete. What do they refer to? An article? A working example system at a URL? - The system running at the URL referenced by the authors gives execution errors when trying to test with images extracted from Google Images."
    },
    {
        "id": 110,
        "text": "La publicación tiene como objetivo mostrar las bondades que tienen las estructuras métricas para la recuperación de imágenes. Este trabajo es la continuación de varios trabajos ya presentados, como por ejemplo. [1] \"Estructuras métricas paralelas en la recuperación de imágenes\", Peña- Jaramillo, E. (Referenciado en el paper) [2] \"Definición de un recuperador de Imágenes basado en Contenidos sobre Espacios Métricos\", Eduardo Peña-Jaramillo, et al. (No referenciado). [3] \"Estructuras Métricas Paralelas en la Recuperación de Imágenes en la Web\", Eduardo Peña-Jaramillo, et al. (No referenciado).  Sobre la referencia número [1] no ha sido posible obtener una copia electrónica, y desde las publicaciones antes citadas [2] y [3], se puede decir que hay un nuevo aporte en los experimentos realizados sobre estructuras GNAT y Spaghetis. Se debe explicar en la publicación que el trabajo no es original desde el punto de vista del autor, y que su extensión se basa en los trabajos [1], [2], [3] u otro que tenga directa relación con el trabajo presentado.  - El texto está bien estructurado y se entiende con facilidad lo que se desea exponer. - Bien en la presentación, no hay problemas graves. Solo mejorar las figuras de las gráficas, sobre todo las tildes, en matlab se puede agregar texto en latex para evitar ese tipo de problemas. La palabra \"más\" aparece en un par de ocasiones sin tilde.  - En la sección de \"Introducción\" si bien se presenta el trabajo en forma general creo que sería importante señalar cual es el estado del arte en estas materias. ¿Hay trabajos relacionados?, ¿Hay referencias importantes?, ¿Cuál es el aporte del trabajo sobre el estado del arte?, etc. Falta una revisión bibliográfica más exhaustiva. - En la sección de \"Extracción de características\" he encontrado algunos detalles como:  - Me ha costado encontrar una definición sobre la técnica de layout ya que solo hay una referencia [1], por lo que intuyo que se ha considerado las características obtenidas de cada sub-imagen como una señal las cuales son mezcladas para obtener el vector que represente a la imagen total, tal como dice en el texto: \"La unión de todas las características extraídas nos da como resultado...\", donde no queda claro el tipo \"unión\" que se realiza.  - También sucede lo mismo cuando se referencia el discriminante de Fisher, nuevamente se hace referencia a [1]. Se debería agregar una fuente más relevante para este punto. - No se explica con detalle el tipo de base de datos utilizada. ¿Es de dominio público o privada?. Qué tipo de imágenes o grupos de imágenes contiene. ¿Cuantas hay por clase?, ¿Hay imágenes repetidas?. Calidad de las imágenes. La idea es disponer de un marco de referencia para que cualquier persona que desee comparar sus algoritmos con los suyos los haga en igualdad de condiciones. - Desde las imágenes mostradas en la figura 2, puedo deducir que base de datos (espero estar equivocado) tiene imágenes repetidas lo que puede producir un sesgo a la hora de calcular los valores de precisión, sensibilidad y especificidad de las imágenes recuperadas. Creo que la base de datos ideal para poder medir de forma correcta la calidad de la recuperación debería contar con imágenes distintas aunque sean de la misma apariencia, pero nunca la misma. Ya que al recuperar un conjunto de imágenes sobre una de consulta, si están repetidas, la cantidad de verdaderos positivos será proporcional a las repetidas lo que se traducirá en un sesgo sobre el cálculo de las métricas.  Recomendaciones  - En el texto se menciona (sección de conclusiones) que las soluciones no son del todo satisfactorias. Creo que en la actualidad existen proyectos como http://similar- images.googlelabs.com/, http://www.like.com/, http://www.tineye.com/, entre otros; que muestran un gran avance en este campo y sería bueno ser revisados.  - Por otro lado, sobre el conjunto de características utilizados recomiendo revisar otro tipos de características que han demostrado ser invariantes a la escala y la rotación. [4] \"Distinctive Image Features from Scale-Invariant Keypoints\". David G. Lowe. International Journal of Computer Vision, 2004. como también su mejora [5] \"SURF: Speeded Up Robust Features\", Computer Vision and Image Understanding (CVIU). Herbert Bay, Andreas Ess, Tinne Tuytelaars, Luc Van Gool. Vol. 110, No. 3, pp. 346--359, 2008.",
        "confidence": 4,
        "evaluation": 1,
        "actual_orientation": 0,
        "language": "es",
        "translation": "The publication aims to show the benefits of metric structures for image retrieval. This work is a continuation of several previously presented works, such as: [1] 'Parallel Metric Structures in Image Retrieval', Peña-Jaramillo, E. (Referenced in the paper) [2] 'Definition of a Content-Based Image Retriever on Metric Spaces', Eduardo Peña-Jaramillo, et al. (Not referenced). [3] 'Parallel Metric Structures in Web Image Retrieval', Eduardo Peña-Jaramillo, et al. (Not referenced). Regarding reference [1], it has not been possible to obtain an electronic copy, and from the aforementioned publications [2] and [3], it can be said that there is a new contribution in the experiments performed on GNAT and Spaghettis structures. It should be explained in the publication that the work is not original from the author's point of view, and that its extension is based on works [1], [2], [3] or another directly related to the presented work. - The text is well structured and what is to be presented is easily understood. - Good presentation, no serious problems. Just improve the graph figures, especially the accents; in MATLAB you can add LaTeX text to avoid this type of problem. The word 'más' appears on a couple of occasions without an accent. - In the 'Introduction' section, although the work is presented in general terms, I think it would be important to indicate the state of the art in these matters. Are there related works? Are there important references? What is the contribution of the work to the state of the art?, etc. A more exhaustive bibliographic review is missing. - In the 'Feature Extraction' section I have found some details such as: - I have had difficulty finding a definition of the layout technique since there is only one reference [1], so I assume that the features obtained from each sub-image have been considered as a signal which are mixed to obtain the vector representing the total image, as stated in the text: 'The union of all extracted features gives us as a result...', where the type of 'union' performed is not clear. - The same happens when referencing Fisher's discriminant, again reference is made to [1]. A more relevant source should be added for this point. - The type of database used is not explained in detail. Is it public domain or private? What type of images or groups of images does it contain? How many per class? Are there repeated images? Image quality. The idea is to have a reference framework so that anyone who wants to compare their algorithms with yours can do so under equal conditions. - From the images shown in figure 2, I can deduce that the database (I hope I'm wrong) has repeated images which can produce a bias when calculating precision, sensitivity and specificity values of retrieved images. I think the ideal database to correctly measure retrieval quality should have different images even if they have the same appearance, but never the same one. Since when retrieving a set of images for a query, if they are repeated, the number of true positives will be proportional to the repeated ones, which will translate into a bias in the calculation of metrics. Recommendations - The text mentions (conclusions section) that the solutions are not entirely satisfactory. I think that currently there are projects such as http://similar-images.googlelabs.com/, http://www.like.com/, http://www.tineye.com/, among others; that show great progress in this field and should be reviewed. - On the other hand, regarding the set of features used, I recommend reviewing other types of features that have proven to be invariant to scale and rotation. [4] 'Distinctive Image Features from Scale-Invariant Keypoints'. David G. Lowe. International Journal of Computer Vision, 2004. as well as its improvement [5] 'SURF: Speeded Up Robust Features', Computer Vision and Image Understanding (CVIU). Herbert Bay, Andreas Ess, Tinne Tuytelaars, Luc Van Gool. Vol. 110, No. 3, pp. 346--359, 2008."
    },
    {
        "id": 130,
        "text": "Es una aplicación interesante, sólo que hay medidas como promedios que no son aditivas, por lo que el diseño debe ser corregido, pues los resultados del sistema pueden ser erróneos (no usar para tomar decisiones hasta eliminar los promedios, estos deben construirse en cada nivel de rol up).",
        "confidence": 5,
        "evaluation": 1,
        "actual_orientation": 0,
        "language": "es",
        "translation": "It is an interesting application, only that there are measures like averages that are not additive, so the design must be corrected, as the system results may be erroneous (do not use for decision making until eliminating the averages; these must be constructed at each roll-up level)."
    }
]



# Orientation labels mapping (model predicts -1, 0, 1)
ORIENTATION_LABELS = {
    -1: "Negative", 
    0: "Neutral",
    1: "Positive"
}

def dummy_predict(text: str, confidence: int, evaluation: int) -> dict:
    """
    Simulate model prediction with dummy logic.
    In production, this would use the actual trained model.
    Returns orientation in [-1, 0, 1] scale.
    """
    # Simple heuristic for demo purposes
    # Combine text sentiment hints with numerical features
    
    positive_words = ["good", "excellent", "clear", "interesting", "novel", "well", 
                      "bueno", "excelente", "claro", "interesante", "novedoso", "bien"]
    negative_words = ["poor", "bad", "unclear", "inconsistent", "missing", "error",
                      "pobre", "malo", "confuso", "inconsistente", "falta", "error"]
    
    text_lower = text.lower()
    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)
    
    # Weighted score calculation
    text_score = (pos_count - neg_count) * 0.3
    eval_score = evaluation * 0.25  # Scale down since evaluation is -2 to 2
    conf_factor = (confidence - 3) * 0.1
    
    raw_score = text_score + eval_score + conf_factor
    
    # Clamp to orientation range [-1, 0, 1] and add some randomness for demo
    predicted_orientation = max(-1, min(1, round(raw_score + random.uniform(-0.3, 0.3))))
    
    # Calculate confidence percentage (simulated)
    model_confidence = random.uniform(0.65, 0.95)
    
    return {
        "predicted_orientation": int(predicted_orientation),
        "orientation_label": ORIENTATION_LABELS[int(predicted_orientation)],
        "model_confidence": round(model_confidence, 2)
    }

def check_misalignment(predicted_orientation: int, evaluation: int, confidence: int, model_confidence: float) -> dict:
    """
    Check if there's a misalignment between prediction and inputs.
    
    Alignment rules:
    1. Aligned when signs are similar (both positive, both negative, or both zero)
    2. If model_confidence > 50%, multiply predicted by 2 to treat it as extreme
    
    Args:
        predicted_orientation: Model prediction in [-1, 0, 1] range
        evaluation: Reviewer's evaluation in [-2, 2] range (already mapped to sign)
        confidence: Reviewer's confidence (1-5)
        model_confidence: Model's probability/confidence (0-1)
    """
    # If probability > 50%, treat prediction as extreme (multiply by 2)
    effective_predicted = predicted_orientation * 2 if model_confidence > 0.50 else predicted_orientation
    
    # Get signs for comparison
    def get_sign(value):
        if value > 0:
            return 1
        elif value < 0:
            return -1
        return 0
    
    pred_sign = get_sign(effective_predicted)
    eval_sign = get_sign(evaluation)
    
    # Aligned when signs match (both positive, both negative, or both zero)
    is_aligned = pred_sign == eval_sign
    is_misaligned = not is_aligned
    
    # Calculate alignment difference for scoring
    alignment_diff = abs(effective_predicted - evaluation)
    
    # Determine if needs attention
    needs_attention = is_misaligned or confidence <= 2
    
    # Generate reason
    reasons = []
    orientation_names = {-1: "Negative", 0: "Neutral", 1: "Positive"}
    sign_names = {-1: "negative", 0: "neutral", 1: "positive"}
    
    if is_misaligned:
        pred_name = orientation_names.get(predicted_orientation, str(predicted_orientation))
        extreme_note = " (treated as extreme due to high confidence)" if model_confidence > 0.50 else ""
        reasons.append(f"Predicted orientation ({pred_name}, {sign_names[pred_sign]} sign{extreme_note}) conflicts with evaluation ({sign_names[eval_sign]} sign)")
    if confidence <= 2:
        reasons.append(f"Low confidence score ({confidence}/5) indicates reviewer uncertainty")
    if len(reasons) == 0:
        reasons.append("Review appears consistent - no concerns detected")
    
    return {
        "is_misaligned": is_misaligned,
        "needs_attention": needs_attention,
        "alignment_diff": alignment_diff,
        "misalignment_score": alignment_diff if is_misaligned else 0,
        "effective_predicted": effective_predicted,
        "reason": " | ".join(reasons)
    }

@app.route('/api/test-samples', methods=['GET'])
def get_test_samples():
    """Return list of test samples for dropdown."""
    samples = [{"id": s["id"], "preview": s["text"][:80] + "..."} for s in TEST_SAMPLES]
    return jsonify(samples)

@app.route('/api/test-sample/<int:sample_id>', methods=['GET'])
def get_test_sample(sample_id: int):
    """Return a specific test sample."""
    sample = next((s for s in TEST_SAMPLES if s["id"] == sample_id), None)
    if sample:
        return jsonify(sample)
    return jsonify({"error": "Sample not found"}), 404

@app.route('/api/predict-orientation', methods=['POST'])
def predict_orientation_route():
    """Predict the orientation of a review."""
    data = request.json
    text = data.get('text', '')
    confidence = data.get('confidence', 3)
    prediction, probabilities = predict_orientation(text, confidence)
    print(probabilities, prediction)
    return jsonify({
        "prediction": int(prediction),
        "probabilities": probabilities.tolist(),
        "orientation_label": ORIENTATION_LABELS[int(prediction)]
    })

@app.route('/api/analyze', methods=['POST'])
async def analyze_review():
    """Analyze a review and return predictions."""
    data = request.json
    
    text = data.get('text', '')
    confidence = data.get('confidence', 3)
    evaluation = data.get('evaluation', 0)
    model_type = data.get('model', 'xlmr')  # Default to xlmr
    
    if not text.strip():
        return jsonify({"error": "Review text is required"}), 400
    
    # Get prediction based on selected model
    if model_type == 'tfidf_lr':
        predicted_label, probabilities = predict_orientation(text, confidence)
        print("TF-IDF LR prediction", predicted_label, probabilities)
    elif model_type == 'xlmr':
        predicted_label, probabilities = predict_orientation_xlm_roberta(text)
        print("XLM-RoBERTa prediction", predicted_label, probabilities)
   
    else:
        return jsonify({"error": "Invalid model type"}), 400
    model_confidence = float(max(probabilities))  # Max probability as confidence
    
    prediction = {
        "predicted_orientation": int(predicted_label),
        "orientation_label": ORIENTATION_LABELS[int(predicted_label)],
        "model_confidence": round(model_confidence, 2),
        "model_used": "TF-IDF Logistic Regression" if model_type == 'tfidf_lr' else "XLM-RoBERTa" if model_type == 'xlmr' else "BERT"
    }
    # Check misalignment - pass original evaluation (not mapped) since we compare signs
    # evaluation is [-2, 2], predicted is [-1, 1]
    misalignment = check_misalignment(
        prediction['predicted_orientation'],
        evaluation,  # Use original evaluation for sign comparison
        confidence,
        model_confidence  # Pass model confidence for extreme prediction check
    )
    reason  = await get_reasoning(text, confidence, evaluation, predicted_label, probabilities)
    misalignment['reason'] = reason
    return jsonify({
        "prediction": prediction,
        "misalignment": misalignment,
        "input": {
            "text_length": len(text),
            "confidence": confidence,
            "evaluation": evaluation
        }
    })

async def get_reasoning(review_text: str, confidence: int, evaluation: int, predicted_orientation: int, probabilities: list[float]) -> dict:
    """
    Get reasoning for a review.
    """
    prompt = f"""
   You are a helpful assistant that analyzes reviews and explains why a predicted orientation was assigned. You are given the review text, the reviewer’s confidence score, the evaluation score, the predicted orientation, the orientation probabilities, and the corresponding labels. Your task is to produce a single paragraph that explains the reasoning behind the predicted orientation.

    The review text contains comments written by the reviewer for the authors and may include notes for the editors.
    The confidence score reflects how confident the reviewer is and ranges from 1 to 5.
    The evaluation score reflects the reviewer’s assessment and ranges from negative two to positive two.
    The predicted orientation represents the model’s interpretation of the overall sentiment of the review. It ranges from negative one to positive one where negative one means strongly negative, zero means neutral, and positive one means strongly positive.
    The probabilities represent the model’s confidence for each possible label.
    The labels list the names of the possible orientation categories.

    For example: 
    Input:
    Review text: "El artículo, según los revisores, no es una contribución científica, pero el tema resulta particularmente interesante de discutir en nuestro congreso. Es por ello que se recomienda aceptar el artículo para su presentación en el Workshop de aplicaciones empresariales en lugar de paper regular."
    Confidence: 4.0
    Evaluation: 1
    Predicted orientation: 1
    Probabilities: [0.12, 0.12,0.76]
    Labels: ["negative", "neutral", "positive"]

   Output:
    Although the reviewer states that the article is not considered a scientific contribution, the overall assessment remains favorable because the topic is described as interesting and worthy of discussion at the conference. This positive framing, along with the recommendation to accept the work for presentation 
    in a workshop setting, aligns with the model’s predicted positive orientation. The high probability assigned to the positive label reflects how the encouraging tone and acceptance decision outweigh the initial critique, while the smaller probabilities for the negative and neutral labels indicate that the model 
    viewed the critique as secondary to the constructive and supportive evaluation.
	

    The review text is: {review_text}
    The confidence is: {confidence}
    The evaluation is: {evaluation}
    The predicted orientation is: {predicted_orientation}
    The probabilities are: {probabilities}
    The labels are: ["negative", "neutral", "positive"]

    """
    global runner

    response = await runner.run(
        input=prompt,
        model="openai/gpt-4o-mini"
    )

    return response.final_output


@app.route('/api/health', methods=['GET'])
async def health_check():
    """Health check endpoint."""
    return jsonify({"status": "healthy", "message": "Ok."})

if __name__ == '__main__':
    app.run(debug=True, port=5001)

