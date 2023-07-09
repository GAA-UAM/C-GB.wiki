To train the CGB model for both multiclass classification and multioutput regression, first, it should be installed. After importing the class, define the model with [hyperparameters](https://github.com/samanemami/C-GB/blob/main/docs/parameters.rst) or use the default values for it. Models run on both Windows and Linux.

To access more examples, plots, and related codes, please refer to [C_GB-EX](https://github.com/samanemami/C_GB-EX).

In the following, the implementation of the algorithm for two problems (classification and regression) is described;

```Python
import sklearn.datasets as dts
from sklearn.model_selection import train_test_split

X, y = dts.make_classification(
    n_samples=2000, n_classes=3, n_clusters_per_class=2,
    random_state=1, n_informative=4)

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

model = cgb_clf(max_depth=20,
                subsample=1,
                loss='log_loss',
                max_features='sqrt',
                learning_rate=0.1,
                random_state=1,
                criterion="squared_error",
                n_estimators=100)

model.fit(x_train, y_train)
print(model.score(x_test, y_test))
confusion_matrix(y_test, model.predict(x_test))
```
Return the mean accuracy regarding the n_classes.
```log

79.67%
array([[151,  16,  24],
       [ 14, 166,  23],
       [ 29,  16, 161]], dtype=int64)
```