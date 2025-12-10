# Dancing with the Stars Data Analysis


## The Data

The data – `dancing with the stars dataset` – comes from Kaggle. It
contains information on the contestants, their ballroom partners,
judges’ scores, and season placements. I chose this data because I am
interested in understanding how the stars win their season and if we can
predict stars end of season placements.

I chose to import a number of packages to read in, model, and visualize
the data.

``` python
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
```

I read in the data using pandas and then displayed the first 5 rows.

``` python
df = pd.read_excel("/Users/aiden/Desktop/DataWrangling/Dancing-with-the-Stars-Data-Analysis/dancing_with_the_stars_dataset.xlsx")
df.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | celebrity_name | ballroom_partner | celebrity_industry | celebrity_homestate | celebrity_homecountry | celebrity_age_during_season | season | week1_judge1_score | week1_judge2_score | week1_judge3_score | ... | week10_avg_judge_score | week10_total_judge_score | week11_judge1_score | week11_judge2_score | week11_judge3_score | week11_judge4_score | week11_avg_judge_score | week11_total_judge_score | results | placement |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Trista Sutter | Louis van Amstel | TV Personality | Indiana | United States | 32 | 1 | 6.0 | 6.0 | 6.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | Eliminated Week 2 | 6 |
| 1 | Evander Holyfield | Edyta Sliwinska | Athlete | Alabama | United States | 42 | 1 | 5.0 | 7.0 | 6.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | Eliminated Week 3 | 5 |
| 2 | Rachel Hunter | Jonathan Roberts | Model | NaN | New Zealand | 35 | 1 | 7.0 | 6.0 | 7.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | Eliminated Week 4 | 4 |
| 3 | Joey McIntyre | Ashly DelGrosso | Singer/Rapper | Massachusetts | United States | 32 | 1 | 7.0 | 7.0 | 6.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 3rd Place | 3 |
| 4 | John O'Hurley | Charlotte Jorgensen | Actor/Actress | Maine | United States | 50 | 1 | 7.0 | 7.0 | 6.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 2nd Place | 2 |

<p>5 rows × 75 columns</p>
</div>

## How does age affect celebrity placement?

Next, I into the oldest and youngest winners by subsetting the data and
sorting values

Youngest:

``` python
df[df['placement'] == 1].sort_values('celebrity_age_during_season', ascending=True).head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | celebrity_name | ballroom_partner | celebrity_industry | celebrity_homestate | celebrity_homecountry | celebrity_age_during_season | season | week1_judge1_score | week1_judge2_score | week1_judge3_score | ... | week10_avg_judge_score | week10_total_judge_score | week11_judge1_score | week11_judge2_score | week11_judge3_score | week11_judge4_score | week11_avg_judge_score | week11_total_judge_score | results | placement |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 273 | Laurie Hernandez | Valentin Chmerkovskiy | Athlete | New Jersey | United States | 16 | 23 | 8.0 | 8.0 | 7.0 | ... | 10.0 | 30.0 | 9.6 | 10.0 | 9.6 | 10.0 | 10.0 | 39.0 | 1st Place | 1 |
| 393 | Xochitl Gomez | Valentin Chmerkovskiy | Actor/Actress | California | United States | 17 | 32 | 6.0 | 6.0 | 6.0 | ... | 10.0 | 30.0 | 10.0 | 10.0 | 10.0 | NaN | 10.0 | 30.0 | 1st Place | 1 |
| 248 | Bindi Irwin | Derek Hough | TV Personality | NaN | Australia | 17 | 21 | 8.0 | 8.0 | 8.0 | ... | 10.0 | 29.0 | 10.0 | 10.0 | 10.0 | NaN | 10.0 | 30.0 | 1st Place | 1 |
| 87 | Shawn Johnson | Mark Ballas | Athlete | Iowa | United States | 17 | 8 | 8.0 | 8.0 | 7.0 | ... | 9.0 | 28.0 | 10.0 | 10.0 | 10.0 | NaN | 10.0 | 30.0 | 1st Place | 1 |
| 379 | Charli D'Amelio | Mark Ballas | Social Media Personality | Connecticut | United States | 18 | 31 | 8.0 | 8.0 | 8.0 | ... | 10.0 | 40.0 | NaN | NaN | NaN | NaN | NaN | NaN | 1st Place | 1 |

<p>5 rows × 75 columns</p>
</div>

Oldest:

``` python
df[df['placement'] == 1].sort_values('celebrity_age_during_season', ascending=False).head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | celebrity_name | ballroom_partner | celebrity_industry | celebrity_homestate | celebrity_homecountry | celebrity_age_during_season | season | week1_judge1_score | week1_judge2_score | week1_judge3_score | ... | week10_avg_judge_score | week10_total_judge_score | week11_judge1_score | week11_judge2_score | week11_judge3_score | week11_judge4_score | week11_avg_judge_score | week11_total_judge_score | results | placement |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 103 | Donny Osmond | Kym Johnson | Singer/Rapper | Utah | United States | 51 | 9 | 7.0 | 6.0 | 7.0 | ... | 10.0 | 29.0 | NaN | NaN | NaN | NaN | NaN | NaN | 1st Place | 1 |
| 126 | Jennifer Grey | Derek Hough | Actor/Actress | New York | United States | 50 | 11 | 8.0 | 8.0 | 8.0 | ... | 10.0 | 30.0 | NaN | NaN | NaN | NaN | NaN | NaN | 1st Place | 1 |
| 223 | Alfonso Ribeiro | Witney Carson | Actor/Actress | New York | United States | 42 | 19 | 9.0 | 9.0 | 9.0 | ... | 9.0 | 38.0 | 10.0 | 10.0 | 10.0 | 10.0 | 10.0 | 40.0 | 1st Place | 1 |
| 321 | Bobby Bones | Sharna Burgess | Radio Personality | Arkansas | United States | 38 | 27 | 7.0 | 6.0 | 7.0 | ... | NaN | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 1st Place | 1 |
| 161 | Donald Driver | Peta Murgatroyd | Athlete | Texas | United States | 37 | 14 | 7.0 | 7.0 | 7.0 | ... | 10.0 | 30.0 | NaN | NaN | NaN | NaN | NaN | NaN | 1st Place | 1 |

<p>5 rows × 75 columns</p>
</div>

These show that the oldest winner is Donny Osmond at 51 and the youngest
is Laurie Hernandez at 16.

Next I ran a linear regression to see how age affects placement for
celebrities.

``` python
age_model = smf.ols('placement ~ celebrity_age_during_season', data=df).fit()

print(age_model.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:              placement   R-squared:                       0.184
    Model:                            OLS   Adj. R-squared:                  0.182
    Method:                 Least Squares   F-statistic:                     88.27
    Date:                Wed, 10 Dec 2025   Prob (F-statistic):           4.80e-19
    Time:                        10:10:00   Log-Likelihood:                -1040.1
    No. Observations:                 394   AIC:                             2084.
    Df Residuals:                     392   BIC:                             2092.
    Df Model:                           1                                         
    Covariance Type:            nonrobust                                         
    ===============================================================================================
                                      coef    std err          t      P>|t|      [0.025      0.975]
    -----------------------------------------------------------------------------------------------
    Intercept                       2.2414      0.514      4.363      0.000       1.231       3.251
    celebrity_age_during_season     0.1172      0.012      9.395      0.000       0.093       0.142
    ==============================================================================
    Omnibus:                       26.299   Durbin-Watson:                   1.077
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):               12.910
    Skew:                           0.247   Prob(JB):                      0.00157
    Kurtosis:                       2.263   Cond. No.                         124.
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

## Does industry affect celebrity placement?

Does industry affect placements? And if so, which industries place
higher? The first section below used a groupby function to see the
average placement of an industry. The second one is a linear regression
to see the correlation between industries and placement.

``` python
df.groupby('celebrity_industry')['placement'].mean().sort_values()
```

    celebrity_industry
    Producer                     2.000000
    Musician                     2.000000
    Fitness Instructor           3.000000
    Motivational Speaker         3.000000
    Military                     3.000000
    Racing Driver                5.000000
    Social Media Personality     5.375000
    Athlete                      6.314607
    Sports Broadcaster           6.500000
    Actor/Actress                6.636364
    Singer/Rapper                6.745763
    TV Personality               6.770492
    News Anchor                  8.000000
    Radio Personality            8.250000
    Model                        8.875000
    Comedian                     8.909091
    Entrepreneur                 9.666667
    Fashion Designer            10.000000
    Beauty Pagent               10.000000
    Astronaut                   10.000000
    Politician                  10.333333
    Journalist                  12.000000
    Magician                    12.000000
    Name: placement, dtype: float64

``` python
industry_model = smf.ols('placement ~ celebrity_industry', data=df).fit()
print(industry_model.summary())
```

                                OLS Regression Results                            
    ==============================================================================
    Dep. Variable:              placement   R-squared:                       0.076
    Model:                            OLS   Adj. R-squared:                  0.021
    Method:                 Least Squares   F-statistic:                     1.383
    Date:                Wed, 10 Dec 2025   Prob (F-statistic):              0.118
    Time:                        10:10:00   Log-Likelihood:                -1064.6
    No. Observations:                 394   AIC:                             2175.
    Df Residuals:                     371   BIC:                             2267.
    Df Model:                          22                                         
    Covariance Type:            nonrobust                                         
    ==================================================================================================================
                                                         coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------------------------------------------
    Intercept                                          6.6364      0.338     19.635      0.000       5.972       7.301
    celebrity_industry[T.Astronaut]                    3.3636      3.733      0.901      0.368      -3.977      10.705
    celebrity_industry[T.Athlete]                     -0.3218      0.519     -0.620      0.536      -1.343       0.699
    celebrity_industry[T.Beauty Pagent]                3.3636      3.733      0.901      0.368      -3.977      10.705
    celebrity_industry[T.Comedian]                     2.2727      1.171      1.941      0.053      -0.030       4.575
    celebrity_industry[T.Entrepreneur]                 3.0303      2.173      1.395      0.164      -1.243       7.303
    celebrity_industry[T.Fashion Designer]             3.3636      3.733      0.901      0.368      -3.977      10.705
    celebrity_industry[T.Fitness Instructor]          -3.6364      3.733     -0.974      0.331     -10.977       3.705
    celebrity_industry[T.Journalist]                   5.3636      3.733      1.437      0.152      -1.977      12.705
    celebrity_industry[T.Magician]                     5.3636      3.733      1.437      0.152      -1.977      12.705
    celebrity_industry[T.Military]                    -3.6364      3.733     -0.974      0.331     -10.977       3.705
    celebrity_industry[T.Model]                        2.2386      0.989      2.263      0.024       0.294       4.183
    celebrity_industry[T.Motivational Speaker]        -3.6364      3.733     -0.974      0.331     -10.977       3.705
    celebrity_industry[T.Musician]                    -4.6364      3.733     -1.242      0.215     -11.977       2.705
    celebrity_industry[T.News Anchor]                  1.3636      2.173      0.628      0.531      -2.909       5.637
    celebrity_industry[T.Politician]                   3.6970      2.173      1.701      0.090      -0.576       7.970
    celebrity_industry[T.Producer]                    -4.6364      3.733     -1.242      0.215     -11.977       2.705
    celebrity_industry[T.Racing Driver]               -1.6364      1.889     -0.866      0.387      -5.352       2.079
    celebrity_industry[T.Radio Personality]            1.6136      1.889      0.854      0.394      -2.102       5.329
    celebrity_industry[T.Singer/Rapper]                0.1094      0.590      0.185      0.853      -1.051       1.270
    celebrity_industry[T.Social Media Personality]    -1.2614      1.357     -0.929      0.353      -3.930       1.407
    celebrity_industry[T.Sports Broadcaster]          -0.1364      2.651     -0.051      0.959      -5.348       5.076
    celebrity_industry[T.TV Personality]               0.1341      0.584      0.230      0.818      -1.014       1.282
    ==============================================================================
    Omnibus:                       31.685   Durbin-Watson:                   0.904
    Prob(Omnibus):                  0.000   Jarque-Bera (JB):               12.403
    Skew:                           0.171   Prob(JB):                      0.00203
    Kurtosis:                       2.201   Cond. No.                         21.9
    ==============================================================================

    Notes:
    [1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

## Which ballroom partner does the best based on their stars final placement?

This utilizes a groupby function to see average placement for ballroom
partners.

``` python
df.groupby('ballroom_partner')['placement'].mean().sort_values()
```

    ballroom_partner
    Charlotte Jorgensen       2.000000
    Derek Hough               2.941176
    Julianne Hough            4.200000
    Daniella Karagach         4.250000
    Mark Ballas               5.150000
    Valentin Chmerkovskiy     5.263158
    Lindsay Arnold            5.400000
    Witney Carson             5.538462
    Cheryl Burke              5.800000
    Damian Whitewood          6.000000
    Maksim Chmerkoskiy        6.000000
    Rylee Arnold              6.000000
    Sasha Farber              6.000000
    Lacey Schwimmer           6.166667
    Jenna Johnson             6.285714
    Kym Johnson               6.285714
    Sharna Burgess            6.571429
    Alan Bersten              6.625000
    Karina Smirnoff           6.722222
    Dmitry Chaplin            7.000000
    Louis van Amstel          7.000000
    Fabian Sanchez            7.000000
    Anna Demidova             7.000000
    Allison Holker            7.250000
    Ashly DelGrosso           7.250000
    Chelsie Hightower         7.285714
    Peta Murgatroyd           7.400000
    Artem Chigvintsev         7.416667
    Corky Ballas              7.500000
    Edyta Sliwinska           7.545455
    Tony Dovolani             7.666667
    Emma Slater               7.800000
    Gleb Savchenko            8.181818
    Anna Trebunskaya          8.181818
    Alec Mazo                 8.400000
    Nick Kosovich             8.500000
    Jonathan Roberts          8.714286
    Britt Stewart             9.250000
    Elena Grinenko            9.500000
    Tristan MacManus          9.600000
    Brandon Armstrong         9.666667
    Keo Motsepe               9.888889
    Andrea Hale              10.000000
    Brian Fortuna            10.000000
    Jesse DeSoto             10.000000
    Kym Herjavec             10.000000
    Koko Iwasaki             10.500000
    Pasha Pashkov            10.600000
    Tyne Stecklein           11.000000
    Henry Byalikov           12.000000
    Inna Brayer              12.000000
    Name: placement, dtype: float64

## Visualizing age vs placement

``` python
plt.figure(figsize=(8, 6))

plt.scatter(
    x = df['celebrity_age_during_season'],
    y = df['placement'],
    alpha=0.6,
)
plt.xlabel("Age During Season")
plt.ylabel("Placement")
plt.title("Age vs Placement in Dancing With the Stars")

plt.show()
```

![](README_files/figure-commonmark/cell-10-output-1.png)

## Visualizing average placement by celebrity industry

``` python
plt.figure(figsize=(14,6))  

sns.barplot(
    data=df,
    y='celebrity_industry',
    x='placement',
    order=df.groupby('celebrity_industry')['placement'].mean().sort_values().index
)

plt.title("Average Placement by Celebrity Industry")
plt.xlabel("Average Placement")
plt.ylabel("Industry")
plt.show()
```

![](README_files/figure-commonmark/cell-11-output-1.png)

## Results

There is a meaningful connection between the celebrity’s age and their
placement as younger celebrities tend to win more than older ones. This
is similar to a celebrity’s industry as producers and musicians tend to
win the most on average with fitness instructors, motivational speakers,
and military coming close behind. It will be interesting to see how this
changes in the future as the fan votes continue to increasingly sway the
competition and with more social media influencers entering, we may see
the social media personality industry win more.

## Link to dataset

https://www.kaggle.com/datasets/brupley/dancing-with-the-stars-dataset
