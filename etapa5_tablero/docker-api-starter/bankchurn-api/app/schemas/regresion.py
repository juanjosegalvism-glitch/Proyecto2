from typing import List

from pydantic import BaseModel, Field, FiniteFloat


class AlojamientoRegresion(BaseModel):
    accommodates: int = Field(ge=1)
    bedrooms: int = Field(ge=0)
    bathrooms: FiniteFloat = Field(ge=0)
    beds: int = Field(ge=1)
    shared_bath: int = Field(ge=0, le=1)
    minimum_nights: int = Field(ge=1)
    availability_365: int = Field(ge=0, le=365)
    number_of_reviews: int = Field(ge=0)
    reviews_per_month: FiniteFloat = Field(ge=0)
    review_scores_rating: FiniteFloat = Field(ge=0, le=5)
    host_is_superhost: int = Field(ge=0, le=1)
    host_identity_verified: int = Field(ge=0, le=1)
    hosts_time_as_host_years: FiniteFloat = Field(ge=0)
    n_amenities: int = Field(ge=0)
    wifi: int = Field(ge=0, le=1)
    kitchen: int = Field(ge=0, le=1)
    parking: int = Field(ge=0, le=1)
    washer: int = Field(ge=0, le=1)
    air_conditioning: int = Field(ge=0, le=1)
    workspace: int = Field(ge=0, le=1)
    long_stay: int = Field(ge=0, le=1)
    has_reviews: int = Field(ge=0, le=1)
    room_type: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    neighbourhood_cleansed: str = Field(min_length=1)


class InputsRegresion(BaseModel):
    inputs: List[AlojamientoRegresion] = Field(min_length=1)


class ResultadosRegresion(BaseModel):
    version: str
    predictions: List[FiniteFloat]