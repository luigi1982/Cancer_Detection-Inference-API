def comp_precision(classes):
  
    '''
        precision:
        returns the percentage of samples that have been accurately classified as positive by the model
    '''

    return classes['TP'] / (classes['TP'] + classes['FP'] + 1e-5)


def comp_sensitivity(classes):
  
    '''
        sensitivity:
        returns the percentage of positive samples that have been detected by the model
    '''

    return classes['TP'] / (classes['TP'] + classes['FN'] + 1e-5)


def comp_specificity(classes):

    '''
        specifity:
        returns the percentage of negative samples that have been correctly detected by the model
    '''

    return classes['TN'] / (classes['TN'] + classes['FP'] + 1e-5)


def comp_f1_score(classes):

    '''
        F1-Score:
        return the harmonic mean of precision and sensitivity
    '''

    prec = comp_precision(classes)
    sens = comp_sensitivity(classes)
    return 2 * (prec * sens) / (prec + sens + 1e-5)


def comp_balanced_accuracy(classes):

    '''
        Balanced Accuracy:
        returns the mean of sensitivity and specifity
    '''

    sens = comp_sensitivity(classes)
    spec = comp_specificity(classes)

    return (sens + spec) / 2


def comp_mcc(classes):

    '''
        Matthews-Correlation-Coefficient
    '''

    return (classes['TP'] * classes['TN'] - classes['FP'] * classes['FN'])/((classes['TP'] + classes['FP']) * (classes['TP'] + classes['FN']) * (classes['TN'] + classes['FP']) * (classes['TN'] + classes['FN']))**0.5


def compute_metrics(classes):
    
    '''
        Return all of the metrics
    '''

    return comp_precision(classes), comp_sensitivity(classes), comp_specificity(classes), comp_f1_score(classes), comp_balanced_accuracy(classes), comp_mcc(classes)