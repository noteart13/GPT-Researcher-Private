import React, { useMemo, useState } from 'react';
import ImageModal from './ImageModal';

type ImageType = any; // Simple type definition to avoid errors

interface ImagesAlbumProps {
  images: ImageType[];
}

const getImageUrl = (image: ImageType) => {
    return typeof image === 'string' ? image : image?.url;
};

const getImageAlt = (image: ImageType, index: number) => {
    if (typeof image === 'string') return `Image ${index + 1}`;
    return image?.title || image?.alt_text || `Image ${index + 1}`;
};

export default function ImagesAlbum({ images }: ImagesAlbumProps) {
    const [isModalOpen, setIsModalOpen] = useState(false);
    const [selectedImage, setSelectedImage] = useState(null);
    const [selectedIndex, setSelectedIndex] = useState(0);
    const [brokenImageUrls, setBrokenImageUrls] = useState<Set<string>>(new Set());
    const validImages = useMemo(() => {
        const seenUrls = new Set<string>();

        return (Array.isArray(images) ? images : []).filter((image) => {
            const url = getImageUrl(image);
            if (!url || seenUrls.has(url) || brokenImageUrls.has(url)) {
                return false;
            }
            seenUrls.add(url);
            return true;
        });
    }, [images, brokenImageUrls]);

    const openModal = (image: ImageType, index: number) => {
        setSelectedImage(getImageUrl(image));
        setSelectedIndex(index);
        setIsModalOpen(true);
    };

    const closeModal = () => {
        setIsModalOpen(false);
        setSelectedImage(null);
    };

    // Handle navigation in modal
    const nextImage = () => {
        const nextIndex = (selectedIndex + 1) % validImages.length;
        setSelectedIndex(nextIndex);
        setSelectedImage(getImageUrl(validImages[nextIndex]));
    };

    const prevImage = () => {
        const prevIndex = (selectedIndex - 1 + validImages.length) % validImages.length;
        setSelectedIndex(prevIndex);
        setSelectedImage(getImageUrl(validImages[prevIndex]));
    };

    // Handle broken images by filtering them out
    const handleImageError = (brokenImage: ImageType) => {
        const url = getImageUrl(brokenImage);
        if (!url) return;
        setBrokenImageUrls((prevUrls) => {
            const nextUrls = new Set(prevUrls);
            nextUrls.add(url);
            return nextUrls;
        });
    };

    if (validImages.length === 0) return null;

    return (
        <div className="w-full h-full min-h-[200px] max-h-[400px]">
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-4 gap-4 pb-4">
                {validImages.map((image: ImageType, index: number) => (
                    <div 
                        key={getImageUrl(image) || index} 
                        className="relative aspect-square bg-gray-700 rounded-lg overflow-hidden hover:shadow-lg transition-shadow duration-300"
                    >
                        <img
                            src={getImageUrl(image)}
                            alt={getImageAlt(image, index)}
                            className="absolute inset-0 w-full h-full object-cover cursor-pointer hover:opacity-90 transition-opacity duration-300"
                            onClick={() => openModal(image, index)}
                            onError={() => handleImageError(image)}
                            loading="lazy"
                        />
                    </div>
                ))}
            </div>

            {selectedImage && (
                <ImageModal
                    imageSrc={selectedImage}
                    isOpen={isModalOpen}
                    onClose={closeModal}
                    onNext={nextImage}
                    onPrev={prevImage}
                />
            )}
        </div>
    );
}
